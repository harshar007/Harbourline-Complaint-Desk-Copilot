import React, { useState } from "react";
import ChatWindow from "../components/ChatWindow.jsx";
import ToolTrace from "../components/ToolTrace.jsx";
import { api } from "../services/api.js";

export default function Assistant() {
  const [sessionId] = useState(() => `desk-${Math.random().toString(36).slice(2, 9)}`);
  const [messages, setMessages] = useState([]);
  const [traces, setTraces] = useState([]);
  const [execMs, setExecMs] = useState(undefined);
  const [agentMode, setAgentMode] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleSend(question) {
    setError("");
    setMessages((prev) => [...prev, { role: "user", content: question }]);
    setLoading(true);
    try {
      const resp = await api.ask(question, sessionId);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: resp.answer,
          sources: resp.sources,
          predictions: resp.predictions,
          blocked: resp.blocked,
        },
      ]);
      setTraces(resp.tool_traces || []);
      setExecMs(resp.execution_time_ms);
      setAgentMode(resp.agent_mode);
    } catch (err) {
      setError(err.message);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Error: ${err.message}`, blocked: true },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>AI Complaint Assistant</h2>
          <p>Session <code>{sessionId}</code> · Tool-selecting copilot with citations, memory, and safety guardrails.</p>
        </div>
        <button
          className="btn"
          onClick={() => {
            setMessages([]);
            setTraces([]);
            setExecMs(undefined);
          }}
        >
          Clear Chat
        </button>
      </div>
      {error && <div className="error-box">{error}</div>}
      <div className="assistant-grid">
        <ChatWindow messages={messages} loading={loading} onSend={handleSend} />
        <ToolTrace traces={traces} executionMs={execMs} agentMode={agentMode} />
      </div>
    </div>
  );
}
