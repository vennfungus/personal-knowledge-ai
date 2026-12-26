"use client";

import { useState, type FormEvent, type ChangeEvent, type ReactNode } from "react";
import { APIError, sendChatMessage, uploadDocument } from "@/lib/api";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: {
    source_id: string;
    source: string | null;
    page_number: number | null;
    text: string;
  }[];
}

// Convert a small, useful subset of Markdown into React elements.
function renderInline(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);

  return parts.map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={index}>{part.slice(2, -2)}</strong>;
    }

    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code
          key={index}
          className="rounded bg-gray-100 px-1.5 py-0.5 font-mono text-xs text-pink-700"
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    if (part.startsWith("*") && part.endsWith("*")) {
      return <em key={index}>{part.slice(1, -1)}</em>;
    }

    return part;
  });
}

function MarkdownContent({ content }: { content: string }) {
  const lines = content.split("\n");
  const blocks: ReactNode[] = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];

    if (!line.trim()) {
      index++;
      continue;
    }

    // Fenced code blocks
    if (line.trim().startsWith("```")) {
      const language = line.trim().slice(3).trim();
      index++;

      const codeLines: string[] = [];

      while (
        index < lines.length &&
        !lines[index].trim().startsWith("```")
      ) {
        codeLines.push(lines[index]);
        index++;
      }

      if (index < lines.length) index++;

      blocks.push(
        <pre
          key={`code-${index}`}
          className="my-3 overflow-x-auto rounded-lg bg-gray-900 p-4 text-sm text-gray-100"
        >
          <code data-language={language || undefined}>
            {codeLines.join("\n")}
          </code>
        </pre>
      );

      continue;
    }

    // Headings
    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);

    if (headingMatch) {
      const level = headingMatch[1].length;
      const headingClass =
        level === 1
          ? "text-lg font-bold"
          : level === 2
            ? "text-base font-bold"
            : "text-sm font-bold";

      blocks.push(
        <p key={`heading-${index}`} className={`${headingClass} mt-3 mb-2`}>
          {renderInline(headingMatch[2])}
        </p>
      );

      index++;
      continue;
    }

    // Unordered lists
    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = [];

      while (
        index < lines.length &&
        /^\s*[-*]\s+/.test(lines[index])
      ) {
        items.push(lines[index].replace(/^\s*[-*]\s+/, ""));
        index++;
      }

      blocks.push(
        <ul key={`list-${index}`} className="my-2 list-disc space-y-1 pl-6">
          {items.map((item, itemIndex) => (
            <li key={itemIndex}>{renderInline(item)}</li>
          ))}
        </ul>
      );

      continue;
    }

    // Ordered lists
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];

      while (
        index < lines.length &&
        /^\s*\d+\.\s+/.test(lines[index])
      ) {
        items.push(lines[index].replace(/^\s*\d+\.\s+/, ""));
        index++;
      }

      blocks.push(
        <ol key={`ordered-${index}`} className="my-2 list-decimal space-y-1 pl-6">
          {items.map((item, itemIndex) => (
            <li key={itemIndex}>{renderInline(item)}</li>
          ))}
        </ol>
      );

      continue;
    }

    // Normal paragraphs
    const paragraphLines = [line];
    index++;

    while (
      index < lines.length &&
      lines[index].trim() &&
      !/^#{1,3}\s+/.test(lines[index]) &&
      !/^\s*[-*]\s+/.test(lines[index]) &&
      !/^\s*\d+\.\s+/.test(lines[index]) &&
      !lines[index].trim().startsWith("```")
    ) {
      paragraphLines.push(lines[index]);
      index++;
    }

    blocks.push(
      <p key={`paragraph-${index}`} className="my-2 leading-6">
        {renderInline(paragraphLines.join(" "))}
      </p>
    );
  }

  return <div className="break-words">{blocks}</div>;
}

function getFriendlyError(error: unknown, action: "chat" | "upload") {
  if (error instanceof APIError) {
    if (error.status === 0) {
      return "Cannot connect to the backend. Please check whether the server is running.";
    }

    if (error.status === 413) {
      return "The file is too large. Maximum file size is 10 MB.";
    }

    if (error.status === 400 || error.status === 422) {
      return error.message || "The request is invalid. Please check your input.";
    }

    if (error.status === 429) {
      return "Too many requests. Please wait a moment and try again.";
    }

    if (error.status >= 500) {
      return "The server encountered a problem. Please try again later.";
    }
  }

  if (error instanceof TypeError) {
    return "Unable to connect to the backend. Please check your connection.";
  }

  return action === "upload"
    ? "Upload failed. Please try again."
    : "Something went wrong. Please try again.";
}

export default function Home() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const [uploadError, setUploadError] = useState(false);

  async function handleFileUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];

    if (!file) return;

    const allowedExtensions = [".txt", ".md"];
    const extension = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();

    if (!allowedExtensions.includes(extension)) {
      setUploadError(true);
      setUploadStatus("Unsupported file format. Only TXT and Markdown (MD) files are supported.");
      event.target.value = "";
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setUploadError(true);
      setUploadStatus("File size must not exceed 10 MB.");
      event.target.value = "";
      return;
    }

    setUploading(true);
    setUploadError(false);
    setUploadStatus("Uploading document...");

    try {
      const response = await uploadDocument(file);

      setUploadError(false);
      setUploadStatus(
        `Successfully uploaded ${response.filename} (${response.chunks_created} chunks created).`
      );

      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: `Document "${response.filename}" has been successfully processed. I can now answer questions about it!`,
        },
      ]);
    } catch (error) {
      setUploadError(true);
      setUploadStatus(`Upload failed: ${getFriendlyError(error, "upload")}`);
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const question = input.trim();

    if (!question || loading || uploading) return;

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: question,
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setLoading(true);

    try {
      const response = await sendChatMessage({
        question,
        top_k: 3,
      });

      const assistantMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: response.answer,
        sources: response.sources,
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: `Sorry, I couldn't process your question.\n\n${getFriendlyError(error, "chat")}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="flex h-dvh flex-col bg-gray-100">
      {/* Header */}
      <header className="flex items-center gap-3 border-b bg-white px-6 py-4 shadow-sm">
        <div className="flex h-10 w-10 items-center justify-center rounded-full bg-blue-600 text-xl text-white">
          AI
        </div>

        <div>
          <h1 className="font-semibold text-gray-900">
            Personal Knowledge AI
          </h1>
          <p className="text-xs text-gray-500">
            Your personal RAG assistant
          </p>
        </div>
      </header>

      {/* Chat messages */}
      <section
        className="flex flex-1 flex-col gap-4 overflow-y-auto px-4 py-6 sm:px-8"
        aria-live="polite"
        aria-label="Chat messages"
      >
        {messages.length === 0 && (
          <div className="m-auto text-center">
            <h2 className="mb-2 text-2xl font-semibold text-gray-800">
              Hello! 👋
            </h2>
            <p className="text-gray-500">
              Ask me anything about your uploaded documents.
            </p>
          </div>
        )}

        {messages.map((message) => (
          <div
            key={message.id}
            className={`flex ${message.role === "user" ? "justify-end" : "justify-start"
              }`}
          >
            <div className="max-w-[85%] sm:max-w-[70%]">
              <div
                className={`rounded-2xl px-4 py-3 text-sm ${message.role === "user"
                    ? "whitespace-pre-wrap rounded-br-sm bg-blue-600 leading-6 text-white"
                    : "rounded-bl-sm border bg-white leading-6 text-gray-800 shadow-sm"
                  }`}
              >
                {message.role === "user" ? (
                  message.content
                ) : (
                  <MarkdownContent content={message.content} />
                )}
              </div>

              {message.sources && message.sources.length > 0 && (
                <details className="mt-2 rounded-lg border bg-white p-3 text-xs text-gray-600">
                  <summary className="cursor-pointer font-semibold text-blue-600">
                    Sources ({message.sources.length})
                  </summary>

                  <div className="mt-3 space-y-3">
                    {message.sources.map((source) => (
                      <div key={source.source_id} className="border-t pt-2">
                        <p className="font-semibold text-gray-800">
                          {source.source || "Unknown document"}
                          {source.page_number !== null &&
                            ` — Page ${source.page_number}`}
                        </p>
                        <p className="mt-1">{source.text}</p>
                      </div>
                    ))}
                  </div>
                </details>
              )}
            </div>
          </div>
        ))}

        {/* Loading indicator */}
        {loading && (
          <div className="flex justify-start" role="status" aria-label="AI is thinking">
            <div className="flex items-center gap-3 rounded-2xl rounded-bl-sm border bg-white px-4 py-3 text-sm text-gray-500 shadow-sm">
              <span>AI is thinking</span>
              <span className="flex gap-1">
                <span className="h-2 w-2 animate-bounce rounded-full bg-blue-500" />
                <span className="h-2 w-2 animate-bounce rounded-full bg-blue-500 [animation-delay:150ms]" />
                <span className="h-2 w-2 animate-bounce rounded-full bg-blue-500 [animation-delay:300ms]" />
              </span>
            </div>
          </div>
        )}
      </section>

      {/* Message input */}
      <footer className="border-t bg-white p-4">
        <div className="mx-auto max-w-4xl">
          {uploadStatus && (
            <p
              role="status"
              className={`mb-2 text-sm ${uploadError ? "text-red-600" : "text-gray-500"
                }`}
            >
              {uploadStatus}
            </p>
          )}

          <form onSubmit={handleSubmit} className="flex items-center gap-3">
            {/* File upload */}
            <label
              className={`rounded-full border border-gray-300 px-4 py-3 text-sm text-gray-700 transition ${uploading
                  ? "cursor-not-allowed opacity-50"
                  : "cursor-pointer hover:bg-gray-100"
                }`}
            >
              {uploading ? "Uploading..." : "📎 Upload"}

              <input
                type="file"
                accept=".txt,.md"
                onChange={handleFileUpload}
                disabled={uploading}
                className="hidden"
              />
            </label>

            {/* Message input */}
            <input
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder="Type your message..."
              disabled={loading || uploading}
              className="flex-1 rounded-full border border-gray-300 px-5 py-3 text-sm text-gray-900 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100 disabled:bg-gray-100"
            />

            <button
              type="submit"
              disabled={loading || uploading || !input.trim()}
              className="rounded-full bg-blue-600 px-6 py-3 text-sm font-medium text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? "Sending..." : "Send"}
            </button>
          </form>

          <p className="mt-2 text-center text-xs text-gray-400">
            Personal Knowledge AI · TXT / MD · Maximum 10 MB
          </p>
        </div>
      </footer>
    </main>
  );
}