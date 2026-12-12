
"use client";

import { useState, type FormEvent, type ChangeEvent } from "react";
import { sendChatMessage, uploadDocument } from "@/lib/api";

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

export default function Home() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  async function handleFileUpload(
    event: ChangeEvent<HTMLInputElement>
  ) {
    const file = event.target.files?.[0];

    if (!file) return;

    // Validate file type
    const allowedExtensions = [".pdf", ".txt"];
    const extension = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();

    if (!allowedExtensions.includes(extension)) {
      setUploadStatus("Only PDF and TXT files are supported.");
      event.target.value = "";
      return;
    }

    // Validate file size (10 MB)
    if (file.size > 10 * 1024 * 1024) {
      setUploadStatus("File size must not exceed 10 MB.");
      event.target.value = "";
      return;
    }

    setUploading(true);
    setUploadStatus("Uploading document...");

    try {
      const response = await uploadDocument(file);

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
      setUploadStatus(
        error instanceof Error
          ? `Upload failed: ${error.message}`
          : "Upload failed. Please try again."
      );
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const question = input.trim();

    if (!question || loading) return;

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
      const errorMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content:
          error instanceof Error
            ? `Error: ${error.message}`
            : "Something went wrong. Please try again.",
      };

      setMessages((prev) => [...prev, errorMessage]);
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
      <section className="flex flex-1 flex-col gap-4 overflow-y-auto px-4 py-6 sm:px-8">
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
            className={`flex ${message.role === "user"
                ? "justify-end"
                : "justify-start"
              }`}
          >
            <div className="max-w-[85%] sm:max-w-[70%]">
              <div
                className={`whitespace-pre-wrap rounded-2xl px-4 py-3 text-sm leading-6 ${message.role === "user"
                    ? "rounded-br-sm bg-blue-600 text-white"
                    : "rounded-bl-sm border bg-white text-gray-800 shadow-sm"
                  }`}
              >
                {message.content}
              </div>

              {message.sources && message.sources.length > 0 && (
                <details className="mt-2 rounded-lg border bg-white p-3 text-xs text-gray-600">
                  <summary className="cursor-pointer font-semibold text-blue-600">
                    Sources ({message.sources.length})
                  </summary>

                  <div className="mt-3 space-y-3">
                    {message.sources.map((source) => (
                      <div
                        key={source.source_id}
                        className="border-t pt-2"
                      >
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

        {loading && (
          <div className="flex justify-start">
            <div className="rounded-2xl border bg-white px-4 py-3 text-sm text-gray-500">
              AI is thinking...
            </div>
          </div>
        )}
      </section>

      {/* Message input */}
      <footer className="border-t bg-white p-4">
        <div className="mx-auto max-w-4xl">

          {/* Upload status */}
          {uploadStatus && (
            <p className="mb-2 text-sm text-gray-500">
              {uploadStatus}
            </p>
          )}

          <form
            onSubmit={handleSubmit}
            className="flex items-center gap-3"
          >
            {/* File upload */}
            <label className="cursor-pointer rounded-full border border-gray-300 px-4 py-3 text-sm text-gray-700 transition hover:bg-gray-100">
              {uploading ? "Uploading..." : "📎 Upload"}

              <input
                type="file"
                accept=".pdf,.txt"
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
              className="flex-1 rounded-full border border-gray-300 px-5 py-3 text-sm text-gray-900 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
            />

            <button
              type="submit"
              disabled={loading || uploading || !input.trim()}
              className="rounded-full bg-blue-600 px-6 py-3 text-sm font-medium text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Send
            </button>
          </form>

          <p className="mt-2 text-center text-xs text-gray-400">
            Personal Knowledge AI · PDF / TXT · Maximum 10 MB
          </p>
        </div>
      </footer>
    </main>
  );
}
