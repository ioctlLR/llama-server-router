// src/chat/assets/history.js - the chat history as the request's messages, kept alternating.
//
// From Strata's web app (serve/web/app.js apiMessages and assistantMessages, Strata 0.1.41, fb58e0db):
// MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors (the notice: NOTICE.md beside this
// file). Changed: a turn whose answer failed (a 409, a 502, an error mid-stream) is left out with its
// question, so the history never sends two user turns in a row (strict-alternation chat templates refuse
// that); a stopped answer still goes back, empty if it had no text, as in Strata. Pure, so
// tests/unit/test_web_ui.py runs it under node.
"use strict";

(function (root) {
  // messages: the page's history; pending: the answer being asked for now (not history yet);
  // userContent(m): a user turn's content (text with its files, and its pictures)
  function apiMessages(messages, pending, userContent) {
    const out = [];
    for (let i = 0; i < messages.length; i++) {
      const m = messages[i];
      if (m.role === "user") {
        const answer = messages[i + 1];
        if (answer && answer.role === "assistant" && answer.error && answer !== pending) { i++; continue; }
        out.push({role: "user", content: userContent(m)});
      } else if (m !== pending && !m.error) {
        // a turn with no answer text (a stop before the first token) still goes back, so the history alternates
        const msg = {role: "assistant", content: m.text || ""};
        if (!m.text && m.reasoning) msg.reasoning_content = m.reasoning;
        out.push(msg);
      }
    }
    return out;
  }
  root.LRChatHistory = {apiMessages};
  if (typeof module !== "undefined" && module.exports) module.exports = {apiMessages};
})(typeof window !== "undefined" ? window : globalThis);
