"""
verifier.py — Action Verification System

After every executed action, the verifier compares pre/post state and returns a
VerificationResult. There are two verification strategies:

  1. DOMVerifier  (html mode)
     Diffs URL, page title, and a structural DOM fingerprint before/after.
     Also checks element-specific postconditions (e.g. input has correct value).

  2. VisualVerifier  (screenshot mode)
     Takes a fresh screenshot and asks the model:
     "Did action X succeed? What changed?"

Both return a VerificationResult that the agent appends to its history.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent import BaseModel
    from computer import BrowserSession, GridCell


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass
class VerificationResult:
    success: bool
    confidence: float        # 0.0 – 1.0
    observation: str         # what the verifier saw
    retry_hint: str = ""     # fed back to agent on failure

    def __str__(self) -> str:
        icon = "✓" if self.success else "✗"
        conf = f"{self.confidence:.0%}"
        hint = f" → {self.retry_hint}" if self.retry_hint and not self.success else ""
        return f"[{icon} {conf}] {self.observation}{hint}"


# ── DOM state snapshot ────────────────────────────────────────────────────────

@dataclass
class DOMSnapshot:
    url: str
    title: str
    dom_hash: str            # SHA-1 of stripped body text (change detector)
    input_values: dict[str, str] = field(default_factory=dict)   # selector → value
    element_exists: dict[str, bool] = field(default_factory=dict)  # selector → present?


def _take_dom_snapshot(
    browser: "BrowserSession",
    watch_selectors: list[str] | None = None,
) -> DOMSnapshot:
    """Capture URL, title, DOM hash, and watched element states."""
    page = browser.page
    url   = page.url
    title = page.title()

    # Hash the visible text content — cheap change detector
    body_text: str = page.evaluate("() => document.body?.innerText ?? ''")
    dom_hash = hashlib.sha1(body_text.encode()).hexdigest()

    input_values: dict[str, str] = {}
    element_exists: dict[str, bool] = {}

    for sel in (watch_selectors or []):
        try:
            val = page.input_value(sel)
            input_values[sel] = val
        except Exception:
            pass
        try:
            count = page.locator(sel).count()
            element_exists[sel] = count > 0
        except Exception:
            element_exists[sel] = False

    return DOMSnapshot(
        url=url,
        title=title,
        dom_hash=dom_hash,
        input_values=input_values,
        element_exists=element_exists,
    )


# ── DOM verifier ──────────────────────────────────────────────────────────────

class DOMVerifier:
    """
    Verifies actions in HTML mode by comparing DOM snapshots.
    Rules per action type:

      navigate     → URL must change
      click        → DOM hash must change OR element disappears (e.g. modal closed)
      double_click → same as click
      right_click  → DOM hash may or may not change (context menus are ephemeral)
      type         → input value must match the typed text
      scroll       → always passes (no reliable DOM signal)
    """

    def verify(
        self,
        action: dict,
        before: DOMSnapshot,
        after: DOMSnapshot,
    ) -> VerificationResult:
        act = action.get("action", "")
        sel = action.get("selector", "")
        text = action.get("text", "")

        # ── navigate ──────────────────────────────────────────────────────────
        if act == "navigate":
            if after.url != before.url:
                return VerificationResult(
                    success=True, confidence=0.95,
                    observation=f"Navigated to {after.url}",
                )
            # URL unchanged but title/DOM may have changed (same-page SPA nav)
            if after.dom_hash != before.dom_hash:
                return VerificationResult(
                    success=True, confidence=0.7,
                    observation="URL unchanged but DOM updated (SPA navigation?)",
                )
            return VerificationResult(
                success=False, confidence=0.85,
                observation=f"URL did not change after navigate (still {before.url})",
                retry_hint="Try waiting for navigation or check if the URL is correct.",
            )

        # ── type ──────────────────────────────────────────────────────────────
        if act == "type" and sel:
            actual = after.input_values.get(sel, "")
            if text and actual == text:
                return VerificationResult(
                    success=True, confidence=0.98,
                    observation=f"Field '{sel}' contains expected text.",
                )
            if text and text.lower() in actual.lower():
                return VerificationResult(
                    success=True, confidence=0.80,
                    observation=f"Field '{sel}' contains text (partial match).",
                )
            if actual:
                return VerificationResult(
                    success=False, confidence=0.85,
                    observation=f"Field '{sel}' has '{actual[:40]}', expected '{text[:40]}'.",
                    retry_hint="Clear the field first with triple-click, then retype.",
                )
            return VerificationResult(
                success=False, confidence=0.60,
                observation=f"Could not read value from '{sel}' after typing.",
                retry_hint="Selector may be wrong or field is not a standard input.",
            )

        # ── click / double_click ──────────────────────────────────────────────
        if act in ("click", "double_click"):
            if after.dom_hash != before.dom_hash:
                return VerificationResult(
                    success=True, confidence=0.85,
                    observation="DOM changed after click — action likely succeeded.",
                )
            if after.url != before.url:
                return VerificationResult(
                    success=True, confidence=0.95,
                    observation=f"Click triggered navigation to {after.url}.",
                )
            if sel and not after.element_exists.get(sel, True):
                return VerificationResult(
                    success=True, confidence=0.75,
                    observation=f"Element '{sel}' is gone after click (e.g. modal/menu closed).",
                )
            # No observable change
            return VerificationResult(
                success=False, confidence=0.5,
                observation="No DOM change detected after click.",
                retry_hint=(
                    "The element may be outside the viewport (try scroll first), "
                    "or the selector may not be interactable. "
                    "Consider switching to screenshot mode."
                ),
            )

        # ── right_click ───────────────────────────────────────────────────────
        if act == "right_click":
            # Context menus don't reliably alter the DOM
            return VerificationResult(
                success=True, confidence=0.55,
                observation="Right-click sent; context menu visibility cannot be DOM-verified.",
            )

        # ── scroll ────────────────────────────────────────────────────────────
        if act == "scroll":
            return VerificationResult(
                success=True, confidence=0.6,
                observation="Scroll executed; position not verified.",
            )

        # ── fallback ──────────────────────────────────────────────────────────
        return VerificationResult(
            success=True, confidence=0.4,
            observation=f"No verification rule for action '{act}'.",
        )


# ── Visual verifier ───────────────────────────────────────────────────────────

_VISUAL_VERIFY_SYSTEM = """You are a verification assistant. You receive:
- The GOAL the agent is pursuing
- The ACTION that was just performed  
- A screenshot taken immediately AFTER the action

Reply with ONLY this JSON (no fences):
{
  "success": true | false,
  "confidence": 0.0 to 1.0,
  "observation": "one sentence describing what you see",
  "retry_hint": "one sentence suggestion if success=false, else empty string"
}"""


class VisualVerifier:
    """
    Verifies actions in screenshot mode by asking the model to compare
    a post-action screenshot against the stated goal + action.
    """

    def __init__(self, model: "BaseModel") -> None:
        self.model = model

    def verify(
        self,
        action: dict,
        post_screenshot_b64: str,
        goal: str,
    ) -> VerificationResult:
        import json, re

        act      = action.get("action", "")
        cell     = action.get("cell", "")
        text     = action.get("text", "")
        reasoning = action.get("reasoning", "")

        action_desc = f"action={act!r}"
        if cell:
            action_desc += f" at cell={cell!r}"
        if text:
            action_desc += f" text={text!r}"
        if reasoning:
            action_desc += f" (agent reasoning: {reasoning})"

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"GOAL: {goal}\n\n"
                            f"ACTION JUST PERFORMED: {action_desc}\n\n"
                            "The screenshot below was taken immediately after the action. "
                            "Did the action succeed? What do you observe?"
                        ),
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": post_screenshot_b64,
                        },
                    },
                ],
            }
        ]

        try:
            raw = self.model.generate(messages, _VISUAL_VERIFY_SYSTEM)

            # Strip fences
            raw = re.sub(r"^```(?:json)?", "", raw.strip()).rstrip("`").strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                raise ValueError("No JSON in visual verifier response")
            data = json.loads(match.group(0))

            return VerificationResult(
                success=bool(data.get("success", False)),
                confidence=float(data.get("confidence", 0.5)),
                observation=str(data.get("observation", "")),
                retry_hint=str(data.get("retry_hint", "")),
            )

        except Exception as e:
            # Verification itself failed — don't block the agent, just flag it
            return VerificationResult(
                success=True,   # optimistic fallback
                confidence=0.2,
                observation=f"Visual verification failed ({e}); proceeding optimistically.",
            )


# ── Unified verifier facade ───────────────────────────────────────────────────

class Verifier:
    """
    Facade used by the agent. Picks DOM or visual verification automatically.

    Usage in agent:
        verifier = Verifier(browser, model)

        # Before action:
        pre = verifier.snapshot(action)

        # Execute the action here …

        # After action:
        result = verifier.verify(action, pre, goal)
    """

    SETTLE_DELAY = 0.5   # seconds to wait after action before verifying

    def __init__(self, browser: "BrowserSession", model: "BaseModel") -> None:
        self._browser = browser
        self._dom  = DOMVerifier()
        self._vis  = VisualVerifier(model)

    def snapshot(self, action: dict) -> DOMSnapshot | None:
        """
        Capture pre-action state. Call this BEFORE executing.
        Returns None if in screenshot mode (no DOM snapshot needed).
        """
        mode = action.get("mode", "html")
        if mode != "html":
            return None

        sel = action.get("selector", "")
        watch = [sel] if sel else []
        try:
            return _take_dom_snapshot(self._browser, watch_selectors=watch)
        except Exception:
            return None

    def verify(
        self,
        action: dict,
        pre_state: DOMSnapshot | None,
        goal: str,
    ) -> VerificationResult:
        """
        Verify the action that was just executed.
        Waits SETTLE_DELAY seconds first to let the page react.
        """
        time.sleep(self.SETTLE_DELAY)

        mode = action.get("mode", "html")
        act  = action.get("action", "")

        # Non-verifiable meta-actions
        if act in ("request_screenshot", "request_html", "done", "scroll", "right_click"):
            return VerificationResult(
                success=True, confidence=0.6,
                observation=f"Action '{act}' not verified (no observable state change expected).",
            )

        # ── HTML mode: DOM diff ───────────────────────────────────────────────
        if mode == "html" and pre_state is not None:
            sel = action.get("selector", "")
            try:
                after = _take_dom_snapshot(
                    self._browser,
                    watch_selectors=[sel] if sel else [],
                )
            except Exception as e:
                return VerificationResult(
                    success=False, confidence=0.3,
                    observation=f"Could not capture post-action DOM: {e}",
                    retry_hint="Page may have crashed or navigated away unexpectedly.",
                )
            return self._dom.verify(action, pre_state, after)

        # ── Screenshot mode: visual diff ──────────────────────────────────────
        try:
            from computer import screenshot_grid
            post_b64, _ = screenshot_grid()
            return self._vis.verify(action, post_b64, goal)
        except Exception as e:
            return VerificationResult(
                success=True, confidence=0.2,
                observation=f"Visual verify skipped: {e}",
            )