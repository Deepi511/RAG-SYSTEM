import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  ArrowRight,
  ArrowUp,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock3,
  Copy,
  Database,
  Download,
  ExternalLink,
  FileText,
  FolderOpen,
  Globe2,
  KeyRound,
  Link2,
  Menu,
  MessageCircle,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import {
  addWebSource,
  askQuestion,
  deleteSource,
  downloadSource,
  getApiKey,
  getHealth,
  getSourceContent,
  getSources,
  setApiKey,
  uploadFile,
} from "./api.js";

const prompts = [
  {
    title: "Summarize the essentials",
    question: "Summarize the main ideas across my documents.",
    icon: Sparkles,
  },
  {
    title: "Find a specific answer",
    question:
      "What are the most important dates and numbers in these documents?",
    icon: Search,
  },
  {
    title: "Compare ideas",
    question: "What are the key differences between the approaches described?",
    icon: BookOpen,
  },
];

function useSessionState(key, initial) {
  const [value, setValue] = useState(() => {
    try {
      return JSON.parse(sessionStorage.getItem(key)) ?? initial;
    } catch {
      return initial;
    }
  });
  useEffect(() => {
    sessionStorage.setItem(key, JSON.stringify(value));
  }, [key, value]);
  return [value, setValue];
}

function sourceName(source) {
  if (!source) return "Untitled source";
  try {
    if (/^https?:\/\//i.test(source)) {
      const url = new URL(source);
      return `${url.hostname}${url.pathname === "/" ? "" : url.pathname}`;
    }
  } catch {
    /* keep the original label */
  }
  return source.split(/[\\/]/).pop();
}

function sourceKind(item) {
  if (item.source_type === "web" || /^https?:\/\//i.test(item.source))
    return "Web page";
  if (item.source_type === "pdf") return "PDF";
  if (item.source_type === "markdown") return "Markdown";
  return "Text file";
}

function AnswerText({ text, sources = [], onCitation }) {
  const answer =
    typeof text === "string" && text.trim()
      ? text
      : "No answer was returned for this question. Check the connection and ask again.";
  return (
    <div className="answer-text">
      {answer.split(/(\[Doc\s+\d+\])/gi).map((part, index) => {
        const match = part.match(/^\[Doc\s+(\d+)\]$/i);
        const sourceIndex = match ? Number(match[1]) - 1 : -1;
        if (sourceIndex >= 0 && sources[sourceIndex]) {
          return (
            <button
              className="citation"
              key={index}
              onClick={() => onCitation(sources[sourceIndex], sourceIndex + 1)}
              title="Open source passage"
            >
              {part}
            </button>
          );
        }
        return <span key={index}>{part}</span>;
      })}
    </div>
  );
}

function Notice({ notice, onClose }) {
  if (!notice) return null;
  const Icon = notice.type === "error" ? AlertCircle : CheckCircle2;
  return (
    <div className={`toast toast-${notice.type || "success"}`} role="status">
      <Icon size={18} />
      <span>{notice.text}</span>
      <button
        className="icon-button"
        onClick={onClose}
        aria-label="Dismiss notification"
      >
        <X size={16} />
      </button>
    </div>
  );
}

function Sidebar({
  page,
  setPage,
  sourceCount,
  health,
  onNewChat,
  onSettings,
  mobileOpen,
  closeMobile,
}) {
  const items = [
    { id: "ask", label: "Ask Atlas", icon: MessageCircle },
    { id: "library", label: "Library", icon: FolderOpen, count: sourceCount },
    { id: "activity", label: "Activity", icon: Activity },
  ];
  return (
    <>
      {mobileOpen && (
        <button
          className="mobile-scrim"
          aria-label="Close navigation"
          onClick={closeMobile}
        />
      )}
      <aside className={`sidebar ${mobileOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark">
            <BookOpen size={23} strokeWidth={2.4} />
          </div>
          <div>
            <strong>atlas</strong>
            <small>DOCUMENT INTELLIGENCE</small>
          </div>
        </div>
        <div className="sidebar-section-label">WORKSPACE</div>
        <nav className="nav-list" aria-label="Main navigation">
          {items.map(({ id, label, icon: Icon, count }) => (
            <button
              key={id}
              className={`nav-item ${page === id ? "active" : ""}`}
              onClick={() => {
                setPage(id);
                closeMobile();
              }}
            >
              <Icon size={19} />
              <span>{label}</span>
              {count !== undefined && <em>{count}</em>}
            </button>
          ))}
        </nav>
        <button
          className="new-chat-button"
          onClick={() => {
            onNewChat();
            closeMobile();
          }}
        >
          <Plus size={17} /> New conversation
        </button>
        <div className="sidebar-spacer" />
        <div className="sidebar-health">
          <span className="sidebar-health-label">SYSTEM STATUS</span>
          <div>
            <span className={`status-dot ${health ? "online" : "offline"}`} />
            API server <b>{health ? "Connected" : "Offline"}</b>
          </div>
          <div>
            <span
              className={`status-dot ${health?.model_available ? "online" : "offline"}`}
            />
            {health?.provider === "groq" ? "Groq model" : "Ollama model"}{" "}
            <b>{health?.model_available ? "Available" : "Unavailable"}</b>
          </div>
        </div>
        <button className="sidebar-settings" onClick={onSettings}>
          <KeyRound size={17} /> Connection settings <ChevronRight size={16} />
        </button>
        <div className="sidebar-footer">
          LOCAL WORKSPACE <span>v1.0</span>
        </div>
      </aside>
    </>
  );
}

function EvidencePanel({ selected, onClose }) {
  return (
    <aside className={`evidence-panel ${selected ? "evidence-visible" : ""}`}>
      <div className="evidence-heading">
        <div>
          <span className="section-kicker">VERIFY THE ANSWER</span>
          <h3>Source evidence</h3>
        </div>
        {selected && (
          <button
            className="icon-button"
            onClick={onClose}
            aria-label="Close source"
          >
            <X size={18} />
          </button>
        )}
      </div>
      {selected ? (
        <>
          <div className="evidence-source-icon">
            {/^https?:\/\//i.test(selected.source.source) ? (
              <Globe2 size={22} />
            ) : (
              <FileText size={22} />
            )}
          </div>
          <div className="evidence-source-name">
            {sourceName(selected.source.source)}
          </div>
          <div className="evidence-source-meta">
            Document {selected.index}
            {selected.source.metadata?.page
              ? ` · Page ${selected.source.metadata.page}`
              : ""}
          </div>
          <div className="divider" />
          <span className="section-kicker">RETRIEVED PASSAGE</span>
          <div className="passage">
            {selected.source.text || selected.source.snippet}
          </div>
          <div className="evidence-path">{selected.source.source}</div>
          {/^https?:\/\//i.test(selected.source.source) && (
            <a
              className="source-link"
              href={selected.source.source}
              target="_blank"
              rel="noreferrer"
            >
              Open original page <ExternalLink size={15} />
            </a>
          )}
          <p className="evidence-note">
            <ShieldCheck size={16} /> Citations are references to retrieved
            passages. Check the passage before relying on an important answer.
          </p>
        </>
      ) : (
        <div className="evidence-empty">
          <div className="evidence-empty-art">
            <BookOpen size={30} />
          </div>
          <strong>Evidence appears here</strong>
          <p>Choose a citation in an answer to read the passage Atlas used.</p>
        </div>
      )}
    </aside>
  );
}

function ChatScreen({
  sources,
  messages,
  question,
  setQuestion,
  onSend,
  asking,
  selectedEvidence,
  setSelectedEvidence,
  endRef,
  onGoLibrary,
}) {
  const hasMessages = messages.length > 0;
  return (
    <div className="chat-layout">
      <div className="chat-main">
        {!hasMessages ? (
          <div className="welcome">
            <div className="welcome-orb">
              <Sparkles size={28} />
            </div>
            <div className="eyebrow">YOUR RESEARCH PARTNER</div>
            <h1>
              Answers you can
              <br />
              <span>trace back to the source.</span>
            </h1>
            <p>
              Ask across your document library. Atlas finds relevant passages,
              writes a concise answer, and shows you where it came from.
            </p>
            {sources.length ? (
              <div className="prompt-grid">
                {prompts.map(({ title, question: sample, icon: Icon }) => (
                  <button
                    key={title}
                    className="prompt-card"
                    onClick={() => onSend(sample)}
                  >
                    <span className="prompt-icon">
                      <Icon size={19} />
                    </span>
                    <strong>{title}</strong>
                    <small>{sample}</small>
                    <ArrowRight size={17} className="prompt-arrow" />
                  </button>
                ))}
              </div>
            ) : (
              <button
                className="primary-button welcome-cta"
                onClick={onGoLibrary}
              >
                <Plus size={17} /> Add your first source{" "}
                <ArrowRight size={16} />
              </button>
            )}
          </div>
        ) : (
          <div className="conversation">
            <div className="conversation-label">
              <span className="status-dot online" /> CURRENT CONVERSATION
            </div>
            {messages.map((message) => (
              <div
                className={`message message-${message.role}`}
                key={message.id}
              >
                <div
                  className={`message-avatar ${message.role === "assistant" ? "assistant-avatar" : ""}`}
                >
                  {message.role === "assistant" ? <Sparkles size={18} /> : "Y"}
                </div>
                <div className="message-body">
                  <div className="message-header">
                    <strong>
                      {message.role === "assistant" ? "Atlas" : "You"}
                    </strong>
                    <span>
                      {new Date(message.at).toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}
                    </span>
                  </div>
                  {message.role === "assistant" ? (
                    <>
                      <AnswerText
                        text={message.content}
                        sources={message.sources}
                        onCitation={(source, index) =>
                          setSelectedEvidence({ source, index })
                        }
                      />
                      {message.sources?.length > 0 && (
                        <div className="message-sources">
                          <span>Sources</span>
                          {message.sources.map((source, index) => (
                            <button
                              key={`${source.doc_id}-${index}`}
                              onClick={() =>
                                setSelectedEvidence({
                                  source,
                                  index: index + 1,
                                })
                              }
                            >
                              <FileText size={14} /> {index + 1}.{" "}
                              {sourceName(source.source)}{" "}
                              <ChevronRight size={13} />
                            </button>
                          ))}
                        </div>
                      )}
                      <div className="message-details">
                        <span>
                          <Clock3 size={14} /> {message.latency?.toFixed(1)}s
                        </span>
                        <span>
                          <Database size={14} />{" "}
                          {message.queryType || "unknown"} query
                        </span>
                        <span
                          className={
                            message.citationCheck
                              ? "detail-good"
                              : "detail-warn"
                          }
                        >
                          {message.citationCheck ? (
                            <Check size={14} />
                          ) : (
                            <AlertCircle size={14} />
                          )}
                          {message.citationCheck
                            ? "Citation check passed"
                            : "Review citations"}
                        </span>
                      </div>
                    </>
                  ) : (
                    <div className="user-text">{message.content}</div>
                  )}
                </div>
              </div>
            ))}
            {asking && (
              <div className="message message-assistant">
                <div className="message-avatar assistant-avatar">
                  <Sparkles size={18} />
                </div>
                <div className="typing">
                  <span />
                  <span />
                  <span /> Searching your library and composing an answer…
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>
        )}
        <form
          className="composer-wrap"
          onSubmit={(event) => {
            event.preventDefault();
            onSend(question);
          }}
        >
          <div className="composer">
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  onSend(question);
                }
              }}
              placeholder={
                sources.length
                  ? "Ask anything about your documents…"
                  : "Add a document to begin asking questions…"
              }
              rows={2}
              disabled={asking}
              aria-label="Ask a question"
            />
            <button
              className="send-button"
              type="submit"
              disabled={!question.trim() || asking}
              aria-label="Send question"
            >
              <ArrowUp size={19} />
            </button>
          </div>
          <div className="composer-hint">
            <span>
              <ShieldCheck size={13} /> Answers grounded in your library
            </span>
            <span>Enter to send · Shift + Enter for a new line</span>
          </div>
        </form>
      </div>
      <EvidencePanel
        selected={selectedEvidence}
        onClose={() => setSelectedEvidence(null)}
      />
    </div>
  );
}

function LibraryScreen({
  sources,
  uploading,
  url,
  setUrl,
  onAddUrl,
  onFiles,
  onPreview,
  onDownload,
  onDelete,
  onRefresh,
  dragActive,
  setDragActive,
}) {
  const inputRef = useRef(null);
  return (
    <div className="page-content">
      <div className="page-heading">
        <div>
          <span className="section-kicker">YOUR KNOWLEDGE BASE</span>
          <h1>Document library</h1>
          <p>
            Keep your reference material in one place. Every source is
            searchable and available for cited answers.
          </p>
        </div>
        <button className="secondary-button" onClick={onRefresh}>
          <RefreshCw size={16} /> Refresh
        </button>
      </div>
      <div className="library-actions">
        <div
          className={`upload-zone ${dragActive ? "drag-active" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={(event) => {
            event.preventDefault();
            setDragActive(false);
          }}
          onDrop={(event) => {
            event.preventDefault();
            setDragActive(false);
            onFiles([...event.dataTransfer.files]);
          }}
        >
          <div className="upload-icon">
            <Upload size={25} />
          </div>
          <h3>
            {uploading ? "Adding documents…" : "Drop files here or browse"}
          </h3>
          <p>PDF, Markdown, or text · up to 20 MB each</p>
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.md,.txt"
            multiple
            hidden
            onChange={(event) => {
              onFiles([...event.target.files]);
              event.target.value = "";
            }}
          />
          <button
            className="primary-button"
            disabled={uploading}
            onClick={() => inputRef.current?.click()}
          >
            <Plus size={16} /> Choose files
          </button>
        </div>
        <form
          className="url-card"
          onSubmit={(event) => {
            event.preventDefault();
            onAddUrl();
          }}
        >
          <div className="url-icon">
            <Link2 size={22} />
          </div>
          <h3>Add a web page</h3>
          <p>Index the readable content of a public page.</p>
          <label htmlFor="source-url">Page URL</label>
          <div className="url-input-wrap">
            <Globe2 size={17} />
            <input
              id="source-url"
              type="url"
              placeholder="https://example.com/article"
              value={url}
              onChange={(event) => setUrl(event.target.value)}
            />
          </div>
          <button
            className="dark-button"
            type="submit"
            disabled={!url.trim() || uploading}
          >
            Add link <ArrowRight size={16} />
          </button>
        </form>
      </div>
      <div className="library-list-header">
        <div>
          <h2>Indexed sources</h2>
          <p>
            {sources.length} {sources.length === 1 ? "source" : "sources"}{" "}
            available for search
          </p>
        </div>
        <span className="library-count">
          {sources.reduce((sum, source) => sum + source.chunks, 0)} passages
          indexed
        </span>
      </div>
      {sources.length ? (
        <div className="source-list">
          {sources.map((source) => (
            <div className="source-row" key={source.source}>
              <div
                className={`source-row-icon ${source.source_type === "web" ? "web" : ""}`}
              >
                {source.source_type === "web" ? (
                  <Globe2 size={21} />
                ) : (
                  <FileText size={21} />
                )}
              </div>
              <div className="source-row-copy">
                <strong title={source.source}>
                  {sourceName(source.source)}
                </strong>
                <span>
                  {sourceKind(source)} <i /> {source.chunks}{" "}
                  {source.chunks === 1 ? "passage" : "passages"}
                </span>
              </div>
              <div className="source-row-actions">
                {source.source_type !== "web" && (
                  <button
                    className="icon-button"
                    title="Download original file"
                    aria-label={`Download ${sourceName(source.source)}`}
                    onClick={() => onDownload(source)}
                  >
                    <Download size={18} />
                  </button>
                )}
                <button
                  className="text-button"
                  onClick={() => onPreview(source)}
                >
                  <Search size={16} /> Preview
                </button>
                <button
                  className="icon-button danger-hover"
                  title="Remove source"
                  aria-label={`Remove ${sourceName(source.source)}`}
                  onClick={() => onDelete(source)}
                >
                  <Trash2 size={18} />
                </button>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="library-empty">
          <FolderOpen size={29} />
          <strong>No documents indexed yet</strong>
          <p>
            Add a file or web page above to start building your searchable
            library.
          </p>
        </div>
      )}
    </div>
  );
}

function ActivityScreen({ activity, sources }) {
  const average = activity.length
    ? activity.reduce((sum, item) => sum + item.latency, 0) / activity.length
    : 0;
  const cited = activity.filter((item) => item.citationCheck).length;
  const maxLatency = Math.max(1, ...activity.map((item) => item.latency));
  return (
    <div className="page-content">
      <div className="page-heading">
        <div>
          <span className="section-kicker">WORKSPACE INSIGHTS</span>
          <h1>Activity overview</h1>
          <p>
            See how your current session is performing, from response time to
            citation checks.
          </p>
        </div>
      </div>
      <div className="stat-grid">
        <div className="stat-card">
          <span>
            <MessageCircle size={19} />
          </span>
          <strong>{activity.length}</strong>
          <small>Questions asked</small>
        </div>
        <div className="stat-card">
          <span>
            <Clock3 size={19} />
          </span>
          <strong>{average.toFixed(1)}s</strong>
          <small>Average response</small>
        </div>
        <div className="stat-card">
          <span>
            <ShieldCheck size={19} />
          </span>
          <strong>
            {cited}/{activity.length}
          </strong>
          <small>Citation checks passed</small>
        </div>
        <div className="stat-card">
          <span>
            <FolderOpen size={19} />
          </span>
          <strong>{sources.length}</strong>
          <small>Indexed sources</small>
        </div>
      </div>
      <div className="activity-grid">
        <section className="activity-card">
          <div className="card-heading">
            <h3>Response time</h3>
            <span>Recent questions</span>
          </div>
          {activity.length ? (
            <div className="bar-chart">
              {activity.slice(-12).map((item, index) => (
                <div
                  className="bar-item"
                  key={`${item.at}-${index}`}
                  title={`${item.latency.toFixed(1)} seconds`}
                >
                  <div className="bar-track">
                    <div
                      style={{
                        height: `${Math.max(8, (item.latency / maxLatency) * 100)}%`,
                      }}
                    />
                  </div>
                  <span>{index + 1}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="chart-empty">
              Your response times will appear after your first question.
            </div>
          )}
        </section>
        <section className="activity-card">
          <div className="card-heading">
            <h3>What these numbers mean</h3>
          </div>
          <div className="insight-row">
            <Clock3 size={19} />
            <div>
              <strong>Response time</strong>
              <p>
                Time spent routing, retrieving, reranking, and generating an
                answer.
              </p>
            </div>
          </div>
          <div className="insight-row">
            <ShieldCheck size={19} />
            <div>
              <strong>Citation check</strong>
              <p>
                Confirms the answer cites supplied passages. It does not
                independently prove every claim.
              </p>
            </div>
          </div>
        </section>
      </div>
      <section className="activity-card recent-card">
        <div className="card-heading">
          <h3>Recent questions</h3>
          <span>This browser session</span>
        </div>
        {activity.length ? (
          <div className="recent-list">
            {[...activity].reverse().map((item, index) => (
              <div className="recent-row" key={`${item.at}-${index}`}>
                <span className="recent-icon">
                  <MessageCircle size={17} />
                </span>
                <div>
                  <strong>{item.question}</strong>
                  <small>
                    {new Date(item.at).toLocaleString()} · {item.sources}{" "}
                    sources · {item.queryType} query
                  </small>
                </div>
                <span className="recent-time">{item.latency.toFixed(1)}s</span>
              </div>
            ))}
          </div>
        ) : (
          <div className="chart-empty">
            No questions yet. Ask Atlas something to begin.
          </div>
        )}
      </section>
    </div>
  );
}

function Dialog({ title, children, onClose, footer }) {
  return (
    <div className="dialog-backdrop" onMouseDown={onClose}>
      <div
        className="dialog"
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="dialog-heading">
          <h2>{title}</h2>
          <button
            className="icon-button"
            onClick={onClose}
            aria-label="Close dialog"
          >
            <X size={20} />
          </button>
        </div>
        {children}
        {footer && <div className="dialog-footer">{footer}</div>}
      </div>
    </div>
  );
}

export default function App({ user, onLogout, loggingOut }) {
  const [page, setPage] = useState(() => {
    const requested = new URLSearchParams(window.location.search).get("view");
    return ["ask", "library", "activity"].includes(requested)
      ? requested
      : "ask";
  });
  const [health, setHealth] = useState(null);
  const [sources, setSources] = useState([]);
  const [messages, setMessages] = useSessionState("atlas_messages", []);
  const [activity, setActivity] = useSessionState("atlas_activity", []);
  const [question, setQuestion] = useState("");
  const [url, setUrl] = useState("");
  const [asking, setAsking] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [notice, setNotice] = useState(null);
  const [sourceError, setSourceError] = useState("");
  const [selectedEvidence, setSelectedEvidence] = useState(null);
  const [preview, setPreview] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [keyInput, setKeyInput] = useState("");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const endRef = useRef(null);

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await getHealth());
    } catch {
      setHealth(null);
    }
  }, []);
  const refreshSources = useCallback(async () => {
    try {
      setSources(await getSources());
      setSourceError("");
    } catch (error) {
      setSourceError(error.message);
      setNotice({ type: "error", text: error.message });
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    refreshSources();
    const timer = setInterval(refreshHealth, 20000);
    return () => clearInterval(timer);
  }, [refreshHealth, refreshSources]);
  useEffect(() => {
    const url = new URL(window.location.href);
    url.searchParams.set("view", page);
    window.history.replaceState(null, "", url);
  }, [page]);
  useEffect(() => {
    if (page === "ask") endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, asking, page]);
  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(null), 6000);
    return () => clearTimeout(timer);
  }, [notice]);

  async function sendQuestion(value) {
    const cleaned = value.trim();
    if (!cleaned || asking) return;
    if (!sources.length) {
      setPage("library");
      setNotice({
        type: "error",
        text: "Add a document before asking a question.",
      });
      return;
    }
    if (!health) {
      setNotice({
        type: "error",
        text: "Cannot reach the API. Start the Python server on port 8000.",
      });
      refreshHealth();
      return;
    }
    if (!health.model_available) {
      setNotice({
        type: "error",
        text:
          health?.provider === "groq"
            ? "Groq is unavailable. Check GROQ_API_KEY and GROQ_MODEL in the backend .env, then restart the API."
            : `Ollama is unavailable. Start Ollama and pull ${health?.model || "the configured model"}.`,
      });
      return;
    }
    const at = new Date().toISOString();
    setMessages((current) => [
      ...current,
      { id: `${Date.now()}-user`, role: "user", content: cleaned, at },
    ]);
    setQuestion("");
    setAsking(true);
    try {
      const result = await askQuestion(cleaned);
      if (typeof result?.answer !== "string" || !result.answer.trim()) {
        throw new Error(
          "The language model returned an empty answer. Please ask again or check the configured model.",
        );
      }
      setMessages((current) => [
        ...current,
        {
          id: `${Date.now()}-assistant`,
          role: "assistant",
          content: result.answer,
          sources: result.sources || [],
          citationCheck: result.citation_check,
          queryType: result.query_type,
          latency: result.latency_seconds,
          at: new Date().toISOString(),
        },
      ]);
      setActivity((current) => [
        ...current,
        {
          question: cleaned,
          latency: result.latency_seconds,
          sources: result.sources?.length || 0,
          citationCheck: result.citation_check,
          queryType: result.query_type,
          at: new Date().toISOString(),
        },
      ]);
      if (result.sources?.length)
        setSelectedEvidence({ source: result.sources[0], index: 1 });
    } catch (error) {
      setNotice({ type: "error", text: error.message });
    } finally {
      setAsking(false);
    }
  }

  async function handleFiles(files) {
    if (!files.length || uploading) return;
    const allowed = [".pdf", ".md", ".txt"];
    const invalid = files.find(
      (file) =>
        !allowed.some((extension) =>
          file.name.toLowerCase().endsWith(extension),
        ) || file.size > 20 * 1024 * 1024,
    );
    if (invalid) {
      setNotice({
        type: "error",
        text: `Unsupported or oversized file: ${invalid.name}. Use PDF, MD, or TXT up to 20 MB.`,
      });
      return;
    }
    setUploading(true);
    let completed = 0;
    try {
      for (const file of files) {
        await uploadFile(file);
        completed += 1;
      }
      await refreshSources();
      setNotice({
        type: "success",
        text: `${completed} ${completed === 1 ? "document" : "documents"} added to your library.`,
      });
    } catch (error) {
      await refreshSources();
      setNotice({
        type: "error",
        text: `${completed} uploaded. ${error.message}`,
      });
    } finally {
      setUploading(false);
    }
  }

  async function handleAddUrl() {
    if (!url.trim() || uploading) return;
    setUploading(true);
    try {
      await addWebSource(url.trim());
      setUrl("");
      await refreshSources();
      setNotice({ type: "success", text: "Web page added to your library." });
    } catch (error) {
      setNotice({ type: "error", text: error.message });
    } finally {
      setUploading(false);
    }
  }

  async function openPreview(source) {
    setPreview({ source, chunks: [], total: 0 });
    setPreviewLoading(true);
    try {
      const result = await getSourceContent(source.source);
      setPreview({ source, chunks: result.chunks, total: result.total });
    } catch (error) {
      setPreview(null);
      setNotice({ type: "error", text: error.message });
    } finally {
      setPreviewLoading(false);
    }
  }

  async function loadMorePreview() {
    if (!preview || previewLoading) return;
    setPreviewLoading(true);
    try {
      const result = await getSourceContent(
        preview.source.source,
        preview.chunks.length,
      );
      setPreview((current) =>
        current
          ? { ...current, chunks: [...current.chunks, ...result.chunks] }
          : null,
      );
    } catch (error) {
      setNotice({ type: "error", text: error.message });
    } finally {
      setPreviewLoading(false);
    }
  }

  async function confirmDelete() {
    if (!deleteTarget || deleting) return;
    setDeleting(true);
    try {
      await deleteSource(deleteTarget.source);
      setDeleteTarget(null);
      await refreshSources();
      setNotice({ type: "success", text: "Source removed from the library." });
    } catch (error) {
      setNotice({ type: "error", text: error.message });
    } finally {
      setDeleting(false);
    }
  }

  function saveKey() {
    setApiKey(keyInput.trim());
    setSettingsOpen(false);
    refreshSources();
    setNotice({
      type: "success",
      text: "Connection settings saved for this browser session.",
    });
  }

  async function downloadOriginal(source) {
    try {
      const blob = await downloadSource(source.source);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = source.filename || sourceName(source.source);
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (error) {
      setNotice({ type: "error", text: error.message });
    }
  }

  return (
    <div className="app-shell">
      <Sidebar
        page={page}
        setPage={setPage}
        sourceCount={sources.length}
        health={health}
        onNewChat={() => {
          setMessages([]);
          setSelectedEvidence(null);
          setPage("ask");
        }}
        onSettings={() => {
          setKeyInput(getApiKey());
          setSettingsOpen(true);
        }}
        mobileOpen={mobileOpen}
        closeMobile={() => setMobileOpen(false)}
      />
      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-button mobile-menu"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={22} />
            </button>
            <span>Workspace</span>
            <ChevronRight size={15} />
            <strong>
              {page === "ask"
                ? "Ask Atlas"
                : page === "library"
                  ? "Library"
                  : "Activity"}
            </strong>
          </div>
          <div className="topbar-right">
            <span
              className={`topbar-status ${health?.model_available ? "ready" : ""}`}
            >
              <span className="status-dot" />
              {health?.model_available
                ? `${health.model} available`
                : health
                  ? "Model unavailable"
                  : "API offline"}
            </span>
            <span className="account-email" title={user.email}>
              {user.email}
            </span>
            <button
              className="account-logout"
              onClick={onLogout}
              disabled={loggingOut}
            >
              {loggingOut ? "Logging out…" : "Log out"}
            </button>
          </div>
        </header>
        {sourceError && (
          <div className="persistent-error" role="alert">
            <AlertCircle size={17} />
            <span>Document index unavailable: {sourceError}</span>
            <button onClick={refreshSources}>Retry</button>
          </div>
        )}
        {page === "ask" && (
          <ChatScreen
            sources={sources}
            messages={messages}
            question={question}
            setQuestion={setQuestion}
            onSend={sendQuestion}
            asking={asking}
            selectedEvidence={selectedEvidence}
            setSelectedEvidence={setSelectedEvidence}
            endRef={endRef}
            onGoLibrary={() => setPage("library")}
          />
        )}
        {page === "library" && (
          <LibraryScreen
            sources={sources}
            uploading={uploading}
            url={url}
            setUrl={setUrl}
            onAddUrl={handleAddUrl}
            onFiles={handleFiles}
            onPreview={openPreview}
            onDownload={downloadOriginal}
            onDelete={setDeleteTarget}
            onRefresh={refreshSources}
            dragActive={dragActive}
            setDragActive={setDragActive}
          />
        )}
        {page === "activity" && (
          <ActivityScreen activity={activity} sources={sources} />
        )}
      </main>
      <Notice notice={notice} onClose={() => setNotice(null)} />
      {preview && (
        <Dialog
          title={sourceName(preview.source.source)}
          onClose={() => setPreview(null)}
        >
          <div className="preview-summary">
            <span>{sourceKind(preview.source)}</span>
            <span>{preview.total} passages</span>
            <span>{preview.source.source}</span>
          </div>
          {previewLoading && !preview.chunks.length ? (
            <div className="dialog-loading">
              <RefreshCw size={19} className="spin" /> Loading passages…
            </div>
          ) : (
            <div className="preview-chunks">
              {preview.chunks.map((chunk, index) => (
                <div className="preview-chunk" key={chunk.doc_id}>
                  <div>
                    <span>PASSAGE {index + 1}</span>
                    {chunk.metadata?.page && (
                      <span>PAGE {chunk.metadata.page}</span>
                    )}
                  </div>
                  <p>{chunk.text}</p>
                </div>
              ))}
            </div>
          )}
          {preview.chunks.length < preview.total && (
            <button
              className="secondary-button load-more"
              onClick={loadMorePreview}
              disabled={previewLoading}
            >
              {previewLoading ? "Loading…" : "Load more passages"}{" "}
              <ChevronDown size={16} />
            </button>
          )}
        </Dialog>
      )}
      {deleteTarget && (
        <Dialog
          title="Remove this source?"
          onClose={() => setDeleteTarget(null)}
          footer={
            <>
              <button
                className="secondary-button"
                onClick={() => setDeleteTarget(null)}
              >
                Cancel
              </button>
              <button
                className="danger-button"
                onClick={confirmDelete}
                disabled={deleting}
              >
                <Trash2 size={16} /> {deleting ? "Removing…" : "Remove source"}
              </button>
            </>
          }
        >
          <p className="dialog-copy">
            <strong>{sourceName(deleteTarget.source)}</strong> and its{" "}
            {deleteTarget.chunks} indexed passages will be removed from the
            library.
          </p>
        </Dialog>
      )}
      {settingsOpen && (
        <Dialog
          title="Connection settings"
          onClose={() => setSettingsOpen(false)}
          footer={
            <>
              <button
                className="secondary-button"
                onClick={() => setSettingsOpen(false)}
              >
                Cancel
              </button>
              <button className="primary-button" onClick={saveKey}>
                <Check size={16} /> Save settings
              </button>
            </>
          }
        >
          <p className="dialog-copy">
            The app connects to the Python API on this machine. If you enabled{" "}
            <code>RAG_API_KEY</code> on the server, enter that key here. It
            stays in this browser session.
          </p>
          <label className="settings-label" htmlFor="api-key">
            API key
          </label>
          <input
            id="api-key"
            className="settings-input"
            type="password"
            placeholder="Optional for local use"
            value={keyInput}
            onChange={(event) => setKeyInput(event.target.value)}
          />
        </Dialog>
      )}
    </div>
  );
}
