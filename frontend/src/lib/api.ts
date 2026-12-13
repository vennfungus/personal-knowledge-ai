const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL;

if (!API_BASE_URL) {
    throw new Error("NEXT_PUBLIC_API_BASE_URL is not configured.");
}

// Types matching FastAPI Pydantic schemas

export interface ChatRequest {
    question: string;
    top_k?: number;
}

export interface Source {
    source_id: string;
    source: string | null;
    page_number: number | null;
    chunk_index: number | null;
    text: string;
}

export interface CitationValidation {
    valid_citations: string[];
    invalid_citations: string[];
    has_citation: boolean;
    is_valid: boolean;
}

export interface ChatResponse {
    question: string;
    answer: string;
    sources: Source[];
    valid_citations: CitationValidation;
    groundedness_evaluation: Record<string, unknown> | null;
}

export interface IngestionResponse {
    filename: string;
    document_id: string;
    chunks_created: number;
    status: string;
}

// Custom API error

export class APIError extends Error {
    status: number;

    constructor(message: string, status: number) {
        super(message);
        this.name = "APIError";
        this.status = status;
    }
}

// Generic request helper

async function request<T>(
    endpoint: string,
    options?: RequestInit
): Promise<T> {
    let response: Response;

    try {
        response = await fetch(`${API_BASE_URL}${endpoint}`, options);
    } catch {
        throw new APIError(
            "Cannot connect to the backend. Please check whether the server is running.",
            0
        );
    }

    if (!response.ok) {
        const errorData = await response.json().catch(() => null);

        const detail =
            typeof errorData?.detail === "string"
                ? errorData.detail
                : "The server could not complete your request.";

        throw new APIError(detail, response.status);
    }

    try {
        return (await response.json()) as T;
    } catch {
        throw new APIError(
            "The server returned an invalid response.",
            response.status
        );
    }
}

// Check backend health

export async function checkHealth() {
    return request<{
        service: string;
        status: string;
    }>("/health");
}

// Send a chat message

export async function sendChatMessage(
    data: ChatRequest
): Promise<ChatResponse> {
    return request<ChatResponse>("/api/chat", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify(data),
    });
}

// Upload a document

export async function uploadDocument(
    file: File
): Promise<IngestionResponse> {
    const formData = new FormData();
    formData.append("file", file);

    return request<IngestionResponse>("/api/ingest", {
        method: "POST",
        body: formData,
    });
}