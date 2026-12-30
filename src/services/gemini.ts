import { GenerationConfig, Question, MediaData } from "../types";

export interface ImageContext {
  subject?: string;
  grade?: string;
  topic?: string;
  mainTopic?: string;
  subTopic?: string;
  stimulus?: string;
  question?: string;
  questionType?: string;
}

export async function generateImage(
  visualPrompt: string,
  context?: ImageContext
): Promise<string> {
  const response = await fetch("/api/gemini/generate-image", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ visualPrompt, context }),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Gagal menghasilkan gambar.");
  }

  return data.imageUrl;
}

export async function generateQuestions(
  config: GenerationConfig,
  sourceContent?: string,
  sourceMedia?: MediaData,
  onImageWarning?: (message: string) => void,
  onImageNotice?: (message: string) => void
): Promise<Question[]> {
  const response = await fetch("/api/gemini/generate-questions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ config, sourceContent, sourceMedia }),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Gagal memproses respons dari AI. Silakan coba lagi.");
  }

  if (data.imageWarning && onImageWarning) {
    onImageWarning(data.imageWarning);
  }
  if (data.imageNotice && onImageNotice) {
    onImageNotice(data.imageNotice);
  }

  return data.questions;
}

export async function suggestSubTopics(
  subject: string,
  topic: string,
  grade: string,
  phase: string,
  count: number = 16
): Promise<string[]> {
  try {
    const response = await fetch("/api/gemini/suggest-subtopics", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ subject, topic, grade, phase, count }),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      console.error("Failed to suggest sub-topics:", errorData.error || response.statusText);
      return [];
    }

    const data = await response.json();
    return Array.isArray(data.subTopics) ? data.subTopics : [];
  } catch (error) {
    console.error("Failed to suggest sub-topics:", error);
    return [];
  }
}
