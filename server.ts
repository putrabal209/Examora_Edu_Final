import express from "express";
import { createServer as createViteServer } from "vite";
import Database from "better-sqlite3";
import dotenv from "dotenv";
import path from "path";
import { fileURLToPath } from "url";
import Anthropic from "@anthropic-ai/sdk";
import { GoogleGenAI, Type } from "@google/genai";
import type { GenerationConfig, Question, MediaData } from "./src/types.ts";

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const db = new Database("examora.db");

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error("GEMINI_API_KEY belum dikonfigurasi. Silakan periksa API key di Settings > Secrets.");
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

interface ImageContext {
  subject?: string;
  grade?: string;
  topic?: string;
  mainTopic?: string;
  subTopic?: string;
  stimulus?: string;
  question?: string;
  questionType?: string;
}

function buildContextualImagePrompt(visualPrompt: string, context?: ImageContext): string {
  const parts: string[] = [];

  if (context) {
    const details: string[] = [];
    if (context.subject) details.push(`Subject: ${context.subject}`);
    if (context.grade) details.push(`Grade level: ${context.grade}`);
    if (context.mainTopic || context.topic) {
      details.push(`Main topic: ${context.mainTopic || context.topic}`);
    }
    if (context.subTopic) details.push(`Specific sub-topic: ${context.subTopic}`);
    if (context.questionType) details.push(`Question format: ${context.questionType}`);
    if (context.stimulus) {
      const compactStimulus = context.stimulus.replace(/\s+/g, " ").trim().slice(0, 450);
      details.push(`Question stimulus context: ${compactStimulus}`);
    }
    if (context.question) {
      const compactQuestion = context.question.replace(/\s+/g, " ").trim().slice(0, 350);
      details.push(`Exact question being asked: ${compactQuestion}`);
    }
    if (details.length > 0) {
      parts.push(`EDUCATIONAL EXAM CONTEXT (must match accurately):\n${details.join("\n")}`);
    }
  }

  parts.push(`VISUAL SPECIFICATION:\n${visualPrompt.trim()}`);

  parts.push(
    [
      "STRICT ILLUSTRATION RULES:",
      "- Style: Clean instructional illustration or flat educational vector diagram on a crisp white background.",
      "- Depict ONLY the exact objects, setup, anatomy, geometry, scenario, or data required by the question context above.",
      "- DO NOT add unrelated decorations, random scenery, watermarks, logos, or extra characters.",
      "- DO NOT reveal, circle, highlight, or spoil the correct answer key inside the image.",
      "- Keep labels minimal and strictly accurate to the question; avoid cluttered or illegible text.",
    ].join("\n")
  );

  return parts.join("\n\n");
}

function isQuotaOrAuthError(error: any): boolean {
  const rawStatus = typeof error?.status === "number" ? error.status : 0;
  const rawMessage = String(error?.message || "");
  return (
    rawStatus === 400 ||
    rawStatus === 403 ||
    rawStatus === 429 ||
    rawMessage.includes("RESOURCE_EXHAUSTED") ||
    rawMessage.includes("PERMISSION_DENIED") ||
    rawMessage.includes("API_KEY_INVALID") ||
    rawMessage.includes("API key not valid")
  );
}

function formatGeminiError(error: any): { status: number; message: string } {
  const rawStatus = typeof error?.status === "number" ? error.status : 500;
  const rawMessage = String(error?.message || "");

  if (
    rawStatus === 403 ||
    rawMessage.includes("PERMISSION_DENIED") ||
    rawMessage.includes("API_KEY_INVALID") ||
    rawMessage.includes("API key not valid")
  ) {
    return {
      status: rawStatus === 403 ? 403 : 400,
      message: "API key Gemini tidak valid atau tidak memiliki izin. Silakan periksa API key di Settings > Secrets.",
    };
  }
  if (rawStatus === 429 || rawMessage.includes("RESOURCE_EXHAUSTED")) {
    return {
      status: 429,
      message:
        "Kuota Gemini API untuk pembuatan gambar tercapai (429). Fitur gambar membutuhkan API key berbayar yang aktif billing di Settings > Secrets.",
    };
  }
  if (rawStatus === 404 || rawMessage.includes("NOT_FOUND")) {
    return {
      status: 404,
      message: "Model Gemini yang diminta tidak ditemukan atau tidak tersedia untuk API key ini.",
    };
  }
  return {
    status: rawStatus >= 400 && rawStatus < 600 ? rawStatus : 500,
    message: rawMessage || "Gagal memproses respons dari AI. Silakan coba lagi.",
  };
}

let rasterQuotaBlockedUntil = 0;

function isImageQuotaZeroError(error: any): boolean {
  const rawStatus = typeof error?.status === "number" ? error.status : 0;
  const rawMessage = String(error?.message || "");
  return (
    rawStatus === 429 ||
    rawMessage.includes("RESOURCE_EXHAUSTED") ||
    rawMessage.includes("limit: 0") ||
    rawMessage.includes("NOT_FOUND")
  );
}

function sanitizeSvg(raw: string): string {
  const trimmed = raw
    .replace(/^```(?:svg|xml|html)?\s*/i, "")
    .replace(/```\s*$/i, "")
    .trim();

  const match = trimmed.match(/<svg[\s\S]*?<\/svg>/i);
  if (!match) {
    throw new Error("Respons AI tidak berisi elemen SVG yang valid.");
  }

  let svg = match[0];

  // Remove dangerous or non-visual elements
  svg = svg
    .replace(/<script[\s\S]*?<\/script>/gi, "")
    .replace(/<foreignObject[\s\S]*?<\/foreignObject>/gi, "")
    .replace(/<iframe[\s\S]*?<\/iframe>/gi, "")
    .replace(/<object[\s\S]*?<\/object>/gi, "")
    .replace(/<embed[^>]*\/?>/gi, "")
    .replace(/<link[^>]*\/?>/gi, "")
    .replace(/<meta[^>]*\/?>/gi, "")
    .replace(/<style[\s\S]*?<\/style>/gi, "")
    .replace(/\s+on[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, "")
    .replace(/\s+(?:xlink:)?href\s*=\s*("[^"]*"|'[^']*')/gi, (attr, val) => {
      const inner = val.slice(1, -1).trim();
      return inner.startsWith("#") ? attr : "";
    })
    .replace(/url\(\s*['"]?https?:\/\/[^)]*\)/gi, "none");

  // Ensure standard namespace and 4:3 viewBox/dimensions
  svg = svg.replace(/<svg\b([^>]*)>/i, (_full, attrs) => {
    let updatedAttrs = attrs;
    if (!/\bxmlns\s*=/i.test(updatedAttrs)) {
      updatedAttrs += ' xmlns="http://www.w3.org/2000/svg"';
    }
    if (!/\bviewBox\s*=/i.test(updatedAttrs)) {
      updatedAttrs += ' viewBox="0 0 800 600"';
    }
    if (!/\bwidth\s*=/i.test(updatedAttrs)) {
      updatedAttrs += ' width="800"';
    }
    if (!/\bheight\s*=/i.test(updatedAttrs)) {
      updatedAttrs += ' height="600"';
    }
    return `<svg${updatedAttrs}>`;
  });

  if (!/<(path|circle|ellipse|rect|line|polyline|polygon|text)\b/i.test(svg)) {
    throw new Error("Diagram SVG yang dihasilkan kosong.");
  }

  return svg;
}

async function generateSvgDiagramWithGemini(
  ai: GoogleGenAI,
  visualPrompt: string,
  context?: ImageContext
): Promise<string> {
  const contextualBlock = buildContextualImagePrompt(visualPrompt, context);
  const svgPrompt = `Create a crisp, accurate, textbook-quality educational SVG vector diagram for a school exam question.

${contextualBlock}

SVG OUTPUT REQUIREMENTS (MANDATORY):
- Output ONLY raw valid SVG markup starting with <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 600" width="800" height="600"> and ending with </svg>.
- Do NOT include markdown fences, comments, or explanations outside the SVG.
- Start with a clean white background: <rect width="800" height="600" fill="#ffffff" />.
- Keep all artwork comfortably inside x: 40..760, y: 40..560 with balanced layout and generous whitespace.
- Use a cohesive educational color palette (#0f172a, #334155, #0891b2, #2563eb, #059669, #d97706, #dc2626, soft fills #f8fafc, #e0f2fe, #dcfce7, #fef3c7).
- Draw real recognizable geometric figures, scientific diagrams, labeled parts, coordinate graphs, charts, anatomy outlines, or clean instructional stick/vector figures matching the exact question context.
- Use clean sans-serif text (font-family="Arial, Helvetica, sans-serif", font-size 14-18px) in Indonesian matching the question terminology. Avoid overlapping labels.
- NEVER reveal, circle, mark, or spoil the correct answer key.
- NEVER include <script>, <foreignObject>, <image>, external URLs, or event handlers.`;

  const response = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: [{ text: svgPrompt }],
  });

  const cleanSvg = sanitizeSvg(response.text || "");
  const base64 = Buffer.from(cleanSvg, "utf-8").toString("base64");
  return `data:image/svg+xml;base64,${base64}`;
}

async function generateImageWithGemini(
  ai: GoogleGenAI,
  visualPrompt: string,
  context?: ImageContext
): Promise<{ imageUrl: string; mode: "raster" | "svg" }> {
  const now = Date.now();

  if (now >= rasterQuotaBlockedUntil) {
    const finalPrompt = buildContextualImagePrompt(visualPrompt, context);
    try {
      const imageResponse = await ai.models.generateContent({
        model: "gemini-2.5-flash-image",
        contents: {
          parts: [{ text: finalPrompt }],
        },
        config: {
          imageConfig: {
            aspectRatio: "4:3",
          },
        },
      });

      for (const part of imageResponse.candidates?.[0]?.content?.parts || []) {
        if (part.inlineData?.data) {
          const mimeType = part.inlineData.mimeType || "image/png";
          return {
            imageUrl: `data:${mimeType};base64,${part.inlineData.data}`,
            mode: "raster",
          };
        }
      }
      throw new Error("Tidak ada data gambar dalam respons AI.");
    } catch (err: any) {
      if (isImageQuotaZeroError(err)) {
        // Avoid repeating failing raster calls while Free Tier quota is unavailable
        rasterQuotaBlockedUntil = Date.now() + 10 * 60 * 1000;
        console.warn(
          "Gemini raster image model unavailable (quota/tier limit); switching to contextual SVG diagram generation."
        );
      } else if (isQuotaOrAuthError(err)) {
        throw err;
      } else {
        console.warn("Raster image generation failed; falling back to contextual SVG diagram.");
      }
    }
  }

  const svgDataUrl = await generateSvgDiagramWithGemini(ai, visualPrompt, context);
  return { imageUrl: svgDataUrl, mode: "svg" };
}

// Initialize Database
db.exec(`
  CREATE TABLE IF NOT EXISTS history (
    id TEXT PRIMARY KEY,
    subject TEXT,
    topic TEXT,
    grade TEXT,
    difficultyCounts TEXT,
    questions TEXT,
    schoolName TEXT,
    authorName TEXT,
    phase TEXT,
    curriculum TEXT,
    schoolType TEXT,
    optionsCount INTEGER,
    source TEXT,
    sourceDetail TEXT,
    withImages INTEGER,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
  )
`);

// Migration: Add columns if they don't exist
const tableInfo = db.prepare("PRAGMA table_info(history)").all() as any[];
const columns = tableInfo.map(c => c.name);
if (!columns.includes("optionsCount")) {
  db.exec("ALTER TABLE history ADD COLUMN optionsCount INTEGER");
  db.exec("ALTER TABLE history ADD COLUMN source TEXT");
  db.exec("ALTER TABLE history ADD COLUMN withImages INTEGER");
  db.exec("ALTER TABLE history ADD COLUMN difficultyCounts TEXT");
}
if (!columns.includes("sourceDetail")) {
  db.exec("ALTER TABLE history ADD COLUMN sourceDetail TEXT");
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: '50mb' }));

  // API Routes
  app.post("/api/gemini/generate-image", async (req, res) => {
    try {
      const { visualPrompt, context } = req.body as {
        visualPrompt?: string;
        context?: ImageContext;
      };
      if (!visualPrompt) {
        return res.status(400).json({ error: "visualPrompt wajib diisi." });
      }
      const ai = getGeminiClient();
      const { imageUrl, mode } = await generateImageWithGemini(ai, visualPrompt, context);
      res.json({ imageUrl, mode });
    } catch (error: any) {
      console.error("Gemini Image API Error:", error);
      const { status, message } = formatGeminiError(error);
      res.status(status).json({ error: message });
    }
  });

  app.post("/api/gemini/generate-questions", async (req, res) => {
    try {
      const { config, sourceContent, sourceMedia } = req.body as {
        config: GenerationConfig;
        sourceContent?: string;
        sourceMedia?: MediaData;
      };

      if (!config) {
        return res.status(400).json({ error: "Konfigurasi soal wajib diisi." });
      }

      const ai = getGeminiClient();
      const model = "gemini-3-flash-preview";

      const totalQuestions = Object.values(config.difficultyCounts).reduce((a, b) => a + b, 0);
      const distribution = Object.entries(config.difficultyCounts)
        .filter(([_, count]) => count > 0)
        .map(([level, count]) => `${level}: ${count} soal`)
        .join(', ');

      const isMultipleChoice = config.questionType === 'Pilihan Ganda' || config.questionType === 'Pilihan Ganda Kompleks';
      const isTrueFalse = config.questionType === 'Benar/Salah';
      const isEssay = config.questionType === 'Uraian' || config.questionType === 'Isian Singkat';
      const isMatching = config.questionType === 'Menjodohkan';
      const isCrossword = config.questionType === 'Teka Teki Silang';

      const prompt = `Buatlah total ${totalQuestions} soal dengan jenis ${config.questionType} untuk mata pelajaran ${config.subject} dengan topik ${config.topic}.
  Distribusi tingkat kognitif (Bloom's Taxonomy): ${distribution}.
  ${config.selectedSubTopics && config.selectedSubTopics.length > 0 ? `FOKUS MATERI SPESIFIK: ${config.selectedSubTopics.join(', ')}.` : ''}
  Jenjang pendidikan: ${config.grade} (${config.phase}).
  Kurikulum: ${config.curriculum}.
  Sekolah: ${config.schoolName}.
  Tahun Pelajaran: ${config.academicYear}.
  Semester: ${config.semester}.
  Sumber materi: ${config.source}${config.sourceDetail ? ` (${config.sourceDetail})` : ''}.
  
  PENTING: Anda HARUS menggunakan materi sumber yang disediakan (teks, file, video, atau link) sebagai referensi UTAMA dan EKSKLUSIF untuk membuat soal. 
  Pastikan soal yang dibuat BENAR-BENAR sesuai dengan isi materi tersebut. Jangan membuat soal di luar konteks materi sumber jika materi tersebut tersedia.
  
  ${sourceContent ? `KONTEN MATERI SUMBER (TEKS):
  ${sourceContent}` : ''}
  
  ${config.source === 'Link' && config.sourceDetail ? `PENTING: Gunakan konten dari URL berikut sebagai referensi utama: ${config.sourceDetail}. Gunakan tool urlContext untuk membaca isinya.` : ''}
  
  ${sourceMedia ? `PENTING: Gunakan file media (video/audio) yang dilampirkan sebagai referensi utama.` : ''}
  
  ATURAN TINGKAT KOGNITIF (WAJIB DIPATUHI):
  1. JIKA level [C1 - Mengingat (Remembering)] atau [C2 - Memahami (Understanding)] (LOTS):
     - Fokus pada identifikasi fakta, definisi, atau penjelasan konsep dasar materi.
     - Hindari kompleksitas berlebih.
  2. JIKA level [C3 - Menerapkan (Applying)] (MOTS):
     - Meminta siswa menggunakan rumus, aturan, atau metode dalam situasi rutin/umum yang sudah dikenal.
     - Fokus pada prosedur penggunaan materi.
  3. JIKA level [C4 - Menganalisis (Analyzing)], [C5 - Mengevaluasi (Evaluating)], atau [C6 - Mencipta (Creating)] (HOTS):
     - Bertindaklah sebagai pakar pembuat soal profesional.
     - WAJIB menyertakan stimulus berbentuk studi kasus, narasi, atau skenario kompleks yang relevan dengan materi dalam properti 'stimulus'.
     - KHUSUS C5 & C6: WAJIB menggunakan format "Paket Soal Berbasis Kasus". 
     - 1 Stimulus (Studi Kasus/Cerita) yang mendalam (minimal 3-4 paragraf) harus digunakan untuk 3-4 soal sekaligus. 
     - Stimulus tersebut harus menyajikan masalah nyata (misal: keterbatasan alat, perbedaan kemampuan siswa, atau kendala lingkungan) sehingga siswa dipaksa mengonstruksi solusi baru.
     - Soal-soal yang mengikuti stimulus tersebut harus saling berkaitan dan mengeksplorasi berbagai aspek dari stimulus yang sama.
     - PENTING: Dalam output JSON, untuk soal-soal dalam satu paket (C5/C6), properti 'stimulus' WAJIB diisi hanya pada SOAL PERTAMA. Soal-soal berikutnya dalam paket yang sama HARUS memiliki properti 'stimulus' berupa string KOSONG ("").
     - KHUSUS C6: Pada bagian awal stimulus (paragraf pertama), WAJIB sertakan kalimat keterangan informasi jumlah soal, contoh: "Stimulus berikut digunakan untuk menjawab soal nomor X sampai Y." (sesuaikan nomornya).
     - KHUSUS C4: Stimulus cukup berupa narasi/kasus singkat yang relevan untuk satu soal saja (format mandiri).
     - Soal harus menuntut siswa untuk berpikir kritis, mengambil keputusan taktis, atau merancang strategi baru berdasarkan situasi tertentu.
     - C4 (Menganalisis): Fokus pada membedakan bagian-bagian, mendeteksi hubungan, atau mencari kaitan antar unsur dalam skenario.
     - C5 (Mengevaluasi/Menilai): Fokus pada menimbang, mengkritik, memberikan justifikasi, atau mengambil keputusan berdasarkan kriteria tertentu.
     - C6 (Mencipta/Merancang): Fokus pada merancang solusi, membangun strategi baru, atau menghasilkan produk inovatif berdasarkan skenario masalah.
     - WAJIB menggunakan Kata Kerja Operasional (KKO) level C6 seperti: "Rancanglah", "Ciptakanlah", "Bangunlah", atau "Rumuskanlah".
     - KHUSUS PILIHAN GANDA: Sertakan pilihan jawaban yang memiliki pengecoh (distractor) kuat yang tampak logis namun salah.
     - KHUSUS C6 PILIHAN GANDA: DILARANG menggunakan kata tanya 'Apa' atau 'Sebutkan'. Gunakan struktur: [Skenario Masalah] + [Tugas Merancang Solusi]. Pilihan jawaban WAJIB berbentuk kombinasi tindakan atau strategi kompleks (minimal 2-3 langkah/komponen).

  ATURAN UMUM:
  - Dilarang membuat soal yang ambigu atau memiliki lebih dari satu jawaban benar kecuali diminta format "Pilihan Ganda Kompleks".
  - Identifikasi konsep kunci dari materi sebelum membuat soal.
  - Sesuaikan kedalaman soal dengan level kognitif yang dipilih.
  - DILARANG menggunakan karakter bintang (*) untuk penebalan (bold), miring (italic), atau daftar poin. Gunakan teks biasa atau penomoran (1, 2, 3) jika diperlukan.
  - PENTING: Jangan gunakan karakter bintang (*) sama sekali dalam output teks.

  ATURAN PENYAJIAN STIMULUS:
  - Setiap kali membuat soal yang melibatkan urutan, prosedur, atau daftar komponen, sajikan stimulus dalam bentuk daftar penomoran (1, 2, 3) atau tabel Markdown agar mudah dibaca oleh siswa.
  - Jangan menggunakan daftar poin dengan simbol bintang (*).
  - Pastikan tabel Markdown memiliki struktur yang sempurna dengan baris pemisah (|---|) dan setiap baris WAJIB diawali serta diakhiri dengan karakter pipe (|).
  - Jangan menggabungkan urutan langkah-langkah dalam satu paragraf panjang.

  ${config.withImages ? `WAJIB: Setiap soal HARUS menyertakan 'visualPrompt' (deskripsi visual dalam Bahasa Inggris) yang benar-benar sesuai konteks soal tersebut.
  INSTRUKSI VISUAL PROMPT (WAJIB DIPATUHI):
  - visualPrompt HARUS secara akurat menggambarkan objek, diagram, skenario, atau situasi yang DITANYAKAN pada soal dan stimulus tersebut (100% sesuai konteks, bukan ilustrasi umum/hiasan).
  - Jangan menampilkan, melingkari, atau membocorkan kunci jawaban di dalam gambar.
  - Deskripsi harus sangat detail secara teknis (misal: jika Matematika, sebutkan ukuran/sudut/angka yang tepat tanpa menampilkan hasil akhirnya; jika IPA/Biologi, sebutkan organ/bagian yang sesuai; jika PJOK, sebutkan posisi tubuh/teknik gerak yang benar).
  - Gunakan gaya 'Clean Instructional Illustration' atau 'Educational Vector Diagram' dengan latar belakang putih polos.
  - Hindari elemen dekoratif yang mengganggu, wajah yang tidak proporsional, watermark, atau teks acak yang tidak relevan.
  - DILARANG mengosongkan visualPrompt.` : ''}
  
  INSTRUKSI KHUSUS JENIS SOAL:
  ${isMultipleChoice ? `- Setiap soal harus memiliki ${config.optionsCount} pilihan jawaban (A-${String.fromCharCode(64 + config.optionsCount)}).
  - PENTING: Distribusikan kunci jawaban (A, B, C, D, E) secara merata di seluruh soal.` : ''}
  ${isTrueFalse ? `- Setiap soal harus memiliki tepat 2 pilihan: "Benar" dan "Salah".
  - Jawaban harus berupa salah satu dari "Benar" atau "Salah".` : ''}
  ${isEssay ? `- Properti 'options' harus berupa array KOSONG [].
  - Properti 'answer' berisi kunci jawaban atau poin-poin jawaban yang diharapkan.` : ''}
  ${isMatching ? `- Buatlah soal menjodohkan yang pedagogis (Premis vs Respon).
  - Kolom A (Premis) berisi minimal 5 pertanyaan/pernyataan.
  - Kolom B (Respon) berisi minimal 7 pilihan jawaban (harus lebih banyak dari Kolom A untuk menghindari guessing).
  - PENTING: Acak urutan pilihan jawaban di Kolom B (Respon) agar tidak berurutan sesuai dengan Kolom A.
  - Properti 'options' berisi daftar item di Kolom B yang SUDAH DIACAK.
  - Properti 'question' berisi daftar item di Kolom A yang dipisahkan oleh karakter newline (\\n). JANGAN sertakan instruksi "Jodohkanlah..." atau nomor urut (1, 2, 3) di dalam properti ini.
  - Properti 'answer' berisi kunci jawaban pasangan yang benar (misal: 1-c, 2-e, 3-a...).
  - Properti 'explanation' berisi instruksi pengerjaan soal.` : ''}
  ${isCrossword ? `- Buatlah Teka Teki Silang (TTS) yang valid dan menantang.
  - Properti 'question' berisi judul TTS.
  - Properti 'crosswordData' harus diisi dengan grid (minimal 10x10), cluesAcross, dan cluesDown.
  - Grid harus konsisten dengan clues. Gunakan '#' untuk blok hitam.
  - Pastikan setiap kata dalam clues ada di grid.` : ''}
  ${config.questionType === 'Pilihan Ganda Kompleks' ? `- Jawaban (answer) bisa lebih dari satu pilihan. Sebutkan semua pilihan yang benar dalam properti 'answer'.` : ''}
  
  Berikan output dalam format JSON array yang berisi objek dengan properti:
  - stimulus: Teks stimulus (teks berita, data tabel, atau kasus dilematis). WAJIB untuk C4-C6. Gunakan bullet points/tabel untuk urutan/prosedur.
  - question: Teks pertanyaan (atau daftar premis untuk Menjodohkan)
  - options: Array string berisi pilihan jawaban (Kolom B untuk Menjodohkan)
  - answer: Jawaban yang benar.
  - explanation: Penjelasan singkat mengapa jawaban tersebut benar.
  - difficulty: Tingkat kognitif (C1, C2, C3, C4, C5, atau C6) sesuai dengan soal tersebut.
  - indicator: Indikator soal (tujuan pembelajaran yang diukur).
  - mainTopic: Topik utama atau materi besar dari soal ini (misal: "Bola Voli"). Jika input MATERI berisi beberapa topik, pilih satu yang paling relevan untuk soal ini. DILARANG menggabungkan beberapa topik dalam satu baris.
  - subTopic: Materi spesifik yang diukur (misal: jika indikator tentang servis voli, maka subTopic adalah "Teknik Servis Bola Voli"). Harus sangat spesifik sesuai konteks soal.
  - elementCP: Elemen atau Capaian Pembelajaran (CP) yang relevan sesuai Kurikulum Merdeka untuk materi ini.
  - learningObjectiveTP: Tujuan Pembelajaran (TP) yang spesifik untuk soal ini.
  - visualPrompt: (Hanya jika diminta soal bergambar) Deskripsi visual dalam Bahasa Inggris yang sangat detail dan spesifik terhadap konten soal. Harus mencakup: 1) Detail teknis kontekstual (angka, posisi, dsb), 2) Gaya 'Clean Instructional Illustration' atau 'Educational Vector', 3) Negative prompt (hindari elemen dekoratif, wajah tidak proporsional, dsb).
  - crosswordData: (Hanya untuk TTS) Objek berisi { cluesAcross: [{number, clue, answer, row, col}], cluesDown: [{number, clue, answer, row, col}], grid: string[][] }
  
  Gunakan Bahasa Indonesia yang baku dan edukatif.`;

      const tools: any[] = [];
      if (config.source === 'Link' && config.sourceDetail) {
        tools.push({ urlContext: {} });
      }

      const contents: any[] = [{ text: prompt }];
      if (sourceMedia) {
        contents.push({
          inlineData: {
            data: sourceMedia.data,
            mimeType: sourceMedia.mimeType,
          },
        });
      }

      const response = await ai.models.generateContent({
        model,
        contents,
        config: {
          tools,
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                stimulus: { type: Type.STRING },
                question: { type: Type.STRING },
                options: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                },
                answer: { type: Type.STRING },
                explanation: { type: Type.STRING },
                difficulty: { type: Type.STRING },
                indicator: { type: Type.STRING },
                mainTopic: { type: Type.STRING },
                subTopic: { type: Type.STRING },
                elementCP: { type: Type.STRING },
                learningObjectiveTP: { type: Type.STRING },
                visualPrompt: { type: Type.STRING },
                crosswordData: {
                  type: Type.OBJECT,
                  properties: {
                    cluesAcross: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.OBJECT,
                        properties: {
                          number: { type: Type.INTEGER },
                          clue: { type: Type.STRING },
                          answer: { type: Type.STRING },
                          row: { type: Type.INTEGER },
                          col: { type: Type.INTEGER },
                        },
                      },
                    },
                    cluesDown: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.OBJECT,
                        properties: {
                          number: { type: Type.INTEGER },
                          clue: { type: Type.STRING },
                          answer: { type: Type.STRING },
                          row: { type: Type.INTEGER },
                          col: { type: Type.INTEGER },
                        },
                      },
                    },
                    grid: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.ARRAY,
                        items: { type: Type.STRING },
                      },
                    },
                  },
                },
              },
              required: [
                "question",
                "options",
                "answer",
                "explanation",
                "difficulty",
                "indicator",
                "subTopic",
                "mainTopic",
                "elementCP",
                "learningObjectiveTP",
                ...(config.withImages ? ["visualPrompt"] : []),
              ],
            },
          },
        },
      });

      let data: any[];
      try {
        data = JSON.parse(response.text || "[]");
      } catch (parseError) {
        console.error("Failed to parse Gemini JSON response:", parseError);
        return res.status(500).json({ error: "Gagal memproses respons dari AI. Silakan coba lagi." });
      }

      const stripAsterisks = (obj: any): any => {
        if (typeof obj === "string") {
          return obj.replace(/\*/g, "");
        }
        if (Array.isArray(obj)) {
          return obj.map(stripAsterisks);
        }
        if (typeof obj === "object" && obj !== null) {
          const newObj: any = {};
          for (const key in obj) {
            newObj[key] = stripAsterisks(obj[key]);
          }
          return newObj;
        }
        return obj;
      };

      const processedQuestions: Question[] = [];
      let imageWarning: string | undefined;
      let imageNotice: string | undefined;
      let fatalImageError: string | undefined;
      let usedSvgFallback = false;

      for (let index = 0; index < data.length; index++) {
        const q = data[index];
        const cleanedQ = stripAsterisks(q);
        const question: Question = {
          ...cleanedQ,
          id: `q-${Date.now()}-${index}`,
        };

        if (config.withImages) {
          const promptText =
            typeof cleanedQ.visualPrompt === "string" ? cleanedQ.visualPrompt.trim() : "";

          if (!promptText) {
            question.imageError = "Deskripsi visual tidak tersedia untuk soal ini.";
            if (!imageWarning) {
              imageWarning = "Sebagian soal belum memiliki deskripsi gambar yang sesuai konteks.";
            }
          } else if (fatalImageError) {
            question.imageError = fatalImageError;
          } else {
            try {
              const generated = await generateImageWithGemini(ai, promptText, {
                subject: config.subject,
                grade: config.grade,
                topic: config.topic,
                mainTopic: cleanedQ.mainTopic,
                subTopic: cleanedQ.subTopic,
                stimulus: cleanedQ.stimulus,
                question: cleanedQ.question,
                questionType: config.questionType,
              });
              question.image = generated.imageUrl;
              if (generated.mode === "svg") {
                usedSvgFallback = true;
              }
            } catch (imgErr: any) {
              const { message } = formatGeminiError(imgErr);
              console.warn(`Image unavailable for question ${index + 1}: ${message}`);
              question.imageError = message;
              imageWarning = message;
              if (isQuotaOrAuthError(imgErr)) {
                fatalImageError = message;
              }
            }
          }
        }

        processedQuestions.push(question);
      }

      if (usedSvgFallback) {
        imageNotice =
          "Ilustrasi soal dibuat dalam format diagram vektor AI (SVG) yang disesuaikan dengan konteks setiap soal, karena kuota gambar foto tidak tersedia pada paket API gratis.";
      }

      res.json({ questions: processedQuestions, imageWarning, imageNotice });
    } catch (error: any) {
      console.error("Gemini Generate Questions Error:", error);
      const { status, message } = formatGeminiError(error);
      res.status(status).json({ error: message });
    }
  });

  app.post("/api/gemini/suggest-subtopics", async (req, res) => {
    try {
      const { subject, topic, grade, phase, count = 16 } = req.body as {
        subject: string;
        topic: string;
        grade: string;
        phase: string;
        count?: number;
      };

      const ai = getGeminiClient();
      const model = "gemini-3-flash-preview";

      const prompt = `Bertindaklah sebagai pakar Kurikulum Merdeka. Berikan ${count} rekomendasi materi spesifik (sub-topik) yang relevan dan mendalam untuk:
  Mata Pelajaran: ${subject}
  Topik Utama: ${topic}
  Jenjang: ${grade} (${phase})
  
  Aturan penulisan:
  1. Materi harus spesifik dan fokus pada satu kompetensi tertentu.
  2. Sesuai dengan Capaian Pembelajaran (CP) Kurikulum Merdeka.
  3. Kalimat singkat dan padat (2-5 kata).
  
  Berikan output dalam format JSON array of strings.
  Contoh jika topik "Bola Voli": ["Teknik Servis Atas", "Teknik Passing Bawah", "Aturan Perolehan Poin", "Posisi Pemain", "Strategi Pertahanan"]`;

      const response = await ai.models.generateContent({
        model,
        contents: [{ text: prompt }],
        config: {
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
          },
        },
      });

      const subTopics = JSON.parse(response.text || "[]");
      res.json({ subTopics });
    } catch (error: any) {
      console.error("Gemini Suggest Subtopics Error:", error);
      const { status, message } = formatGeminiError(error);
      res.status(status).json({ error: message });
    }
  });

  app.post("/api/claude/generate", async (req, res) => {
    try {
      const { prompt, systemPrompt } = req.body;
      
      const apiKey = process.env.ANTHROPIC_API_KEY;
      if (!apiKey) {
        return res.status(400).json({ 
          error: "ANTHROPIC_API_KEY is not configured.",
          details: "Please add ANTHROPIC_API_KEY in the Settings menu of AI Studio to use Claude."
        });
      }

      const anthropic = new Anthropic({ apiKey });

      const response = await anthropic.messages.create({
        model: "claude-3-5-sonnet-20241022",
        max_tokens: 8192,
        system: systemPrompt,
        messages: [
          { role: "user", content: prompt }
        ],
        temperature: 0.7,
      });

      const content = response.content[0];
      if (content.type === 'text') {
        res.json({ text: content.text });
      } else {
        res.status(500).json({ error: "Unexpected response format from Claude" });
      }
    } catch (error: any) {
      console.error("Claude API Error:", error);
      res.status(500).json({ error: error.message || "Failed to call Claude API" });
    }
  });

  app.get("/api/history", (req, res) => {
    const rows = db.prepare("SELECT * FROM history ORDER BY created_at DESC").all();
    res.json(rows.map(row => ({
      ...row,
      questions: JSON.parse(row.questions as string),
      difficultyCounts: JSON.parse(row.difficultyCounts as string || '{}')
    })));
  });

  app.post("/api/history", (req, res) => {
    const { id, subject, topic, grade, difficultyCounts, questions, schoolName, authorName, phase, curriculum, schoolType, optionsCount, source, sourceDetail, withImages } = req.body;
    const stmt = db.prepare(`
      INSERT INTO history (id, subject, topic, grade, difficultyCounts, questions, schoolName, authorName, phase, curriculum, schoolType, optionsCount, source, sourceDetail, withImages)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    stmt.run(id, subject, topic, grade, JSON.stringify(difficultyCounts), JSON.stringify(questions), schoolName, authorName, phase, curriculum, schoolType, optionsCount, source, sourceDetail, withImages ? 1 : 0);
    res.json({ success: true });
  });

  app.delete("/api/history/:id", (req, res) => {
    db.prepare("DELETE FROM history WHERE id = ?").run(req.params.id);
    res.json({ success: true });
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.join(__dirname, "dist")));
    app.get("*", (req, res) => {
      res.sendFile(path.join(__dirname, "dist", "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
