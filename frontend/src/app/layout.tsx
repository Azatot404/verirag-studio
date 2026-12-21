import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VeriRAG Studio — Hybrid RAG & LLM Eval Workbench",
  description: "Hybrid BM25 + Vector RRF retrieval, Ollama/vLLM/OpenAI inference, and automated LLM-as-a-Judge evals.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased selection:bg-indigo-500/30 selection:text-indigo-200">
        {children}
      </body>
    </html>
  );
}
