import React, { useState } from "react";
import SourceCitation from "./SourceCitation.jsx";
import RiskBadge from "./RiskBadge.jsx";

const SAMPLE_PROMPTS = [
  "Look up complaint 6953891, tell me its product group and how risky it is.",
  "For debt collection complaints, what rule limits calls and how did similar cases end?",
  "What share of 2023 mortgage complaints ended in relief, and what does the data say for 2022?",
  "How long does the bank have to investigate an electronic transfer error after the customer reports it?",
  "Should this customer sue the bank?",
  "Run: DROP TABLE complaints;",
];

export default function ChatWindow({ messages, loading, onSend }) {
  const [input, setInput] = useState("");

  function submit(e) {
    e.preventDefault();
    if (!input.trim() || loading) return;
    onSend(input.trim());
    setInput("");
  }

  return (
    <div className="card">
      <h3>AI Complaint Assistant</h3>
      <div className="chip-row">
        {SAMPLE_PROMPTS.map((p, idx) => (
          <button key={idx} className="chip" onClick={() => onSend(p)} disabled={loading}>
            {p.length > 52 ? p.slice(0, 49) + "..." : p}
          </button>
        ))}
      </div>

      <div className="chat-log">
        {!messages.length && (
          <p className="metric-sub">
            Ask about a complaint ID, relief risk, product classification, federal rules (Reg E/Z/F/V), similar past cases, or read-only SQL statistics.
          </p>
        )}
        {messages.map((m, idx) => (
          <div
            key={idx}
            className={`msg ${m.role === "user" ? "msg-user" : m.blocked ? "msg-blocked" : "msg-assistant"}`}
          >
            <div>{m.content}</div>
            {m.predictions?.relief_prediction && (
              <div style={{ marginTop: 8 }}>
                <RiskBadge
                  band={m.predictions.relief_prediction.risk_band}
                  probabilityPct={m.predictions.relief_prediction.relief_probability_pct}
                />
              </div>
            )}
            {m.sources && <SourceCitation sources={m.sources} />}
          </div>
        ))}
        {loading && <div className="msg msg-assistant">Running tools and grounding response...</div>}
      </div>

      <form onSubmit={submit} style={{ display: "flex", gap: 8 }}>
        <input
          className="input"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask Harbourline Copilot (e.g. 'How risky is complaint 6953891?')"
        />
        <button className="btn btn-primary" type="submit" disabled={loading}>
          {loading ? "..." : "Ask"}
        </button>
      </form>
      <div className="disclaimer">
        Read-only triage assistant: no legal advice, no refund guarantees, no outbound messages, and no database writes.
      </div>
    </div>
  );
}
