import { GenerationConfig, Question, MediaData } from "../types";
import { generateImage } from "./gemini";

export async function generateQuestionsClaude(
  config: GenerationConfig, 
  sourceContent?: string,
  sourceMedia?: MediaData
): Promise<Question[]> {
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

  const systemPrompt = `Bertindaklah sebagai pakar pembuat soal profesional. Anda akan membuat soal berkualitas tinggi sesuai dengan Kurikulum Merdeka.
  
  ATURAN OUTPUT:
  - Output HARUS berupa JSON array yang valid.
  - JANGAN sertakan teks penjelasan di luar JSON.
  - JANGAN gunakan karakter bintang (*) untuk penebalan atau daftar.
  - Gunakan Bahasa Indonesia yang baku dan edukatif.`;

  const prompt = `Buatlah total ${totalQuestions} soal dengan jenis ${config.questionType} untuk mata pelajaran ${config.subject} dengan topik ${config.topic}.
  Distribusi tingkat kognitif (Bloom's Taxonomy): ${distribution}.
  ${config.selectedSubTopics && config.selectedSubTopics.length > 0 ? `FOKUS MATERI SPESIFIK: ${config.selectedSubTopics.join(', ')}.` : ''}
  Jenjang pendidikan: ${config.grade} (${config.phase}).
  Kurikulum: ${config.curriculum}.
  Sekolah: ${config.schoolName}.
  Tahun Pelajaran: ${config.academicYear}.
  Semester: ${config.semester}.
  Sumber materi: ${config.source}${config.sourceDetail ? ` (${config.sourceDetail})` : ''}.
  
  PENTING: Anda HARUS menggunakan materi sumber yang disediakan sebagai referensi UTAMA dan EKSKLUSIF. 
  
  ${sourceContent ? `KONTEN MATERI SUMBER (TEKS):
  ${sourceContent}` : ''}
  
  ${config.source === 'Link' && config.sourceDetail ? `PENTING: Gunakan konten dari URL berikut sebagai referensi utama: ${config.sourceDetail}.` : ''}
  
  ATURAN TINGKAT KOGNITIF:
  1. [C1-C2] (LOTS): Fokus pada fakta dan konsep dasar.
  2. [C3] (MOTS): Fokus pada penerapan prosedur.
  3. [C4-C6] (HOTS): 
     - KHUSUS C5 & C6: WAJIB menggunakan format "Paket Soal Berbasis Kasus". 1 Stimulus (Studi Kasus/Cerita) yang mendalam (minimal 3-4 paragraf) harus digunakan untuk 3-4 soal sekaligus. Stimulus tersebut harus menyajikan masalah nyata (misal: keterbatasan alat, perbedaan kemampuan siswa, atau kendala lingkungan) sehingga siswa dipaksa mengonstruksi solusi baru.
     - KHUSUS C4: Cukup gunakan stimulus narasi/kasus singkat yang relevan untuk satu soal saja (format mandiri).
     - Fokus pada analisis, evaluasi, dan kreasi.
     - KHUSUS C6: WAJIB menggunakan Kata Kerja Operasional (KKO) seperti: "Rancanglah", "Ciptakanlah", "Bangunlah", atau "Rumuskanlah". Pada awal stimulus, sertakan kalimat: "Stimulus berikut digunakan untuk menjawab soal nomor X sampai Y."
     - PENTING: Dalam output JSON, untuk soal-soal dalam satu paket (C5/C6), properti 'stimulus' WAJIB diisi hanya pada SOAL PERTAMA. Soal-soal berikutnya dalam paket yang sama HARUS memiliki properti 'stimulus' berupa string KOSONG ("").
  
  ATURAN PENYAJIAN:
  - Gunakan tabel Markdown atau daftar penomoran (1, 2, 3) untuk stimulus yang kompleks.
  - JANGAN gunakan simbol bintang (*).
  
  ${config.withImages ? `Sertakan visualPrompt (deskripsi visual dalam Bahasa Inggris) yang detail untuk setiap soal.` : ''}
  
  INSTRUKSI KHUSUS JENIS SOAL:
  ${isMultipleChoice ? `- Setiap soal harus memiliki ${config.optionsCount} pilihan jawaban (A-${String.fromCharCode(64 + config.optionsCount)}).` : ''}
  ${isTrueFalse ? `- Pilihan: ["Benar", "Salah"].` : ''}
  ${isEssay ? `- options: []. answer: kunci jawaban detail.` : ''}
  ${isMatching ? `- Kolom A (Premis) vs Kolom B (Respon). options: daftar Kolom B yang diacak. question: daftar Kolom A dipisahkan newline.` : ''}
  ${isCrossword ? `- crosswordData: { cluesAcross, cluesDown, grid }.` : ''}
  
  FORMAT JSON:
  [
    {
      "stimulus": "...",
      "question": "...",
      "options": ["...", "..."],
      "answer": "...",
      "explanation": "...",
      "difficulty": "C...",
      "indicator": "...",
      "mainTopic": "...",
      "subTopic": "...",
      "elementCP": "...",
      "learningObjectiveTP": "...",
      "visualPrompt": "..."
    }
  ]`;

  try {
    const response = await fetch("/api/claude/generate", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ prompt, systemPrompt }),
    });

    if (!response.ok) {
      const errorData = await response.json();
      const errorMessage = errorData.details || errorData.error || "Gagal menghubungi Claude API";
      throw new Error(errorMessage);
    }

    const data = await response.json();
    const rawQuestions: any[] = JSON.parse(data.text);
    
    const questions: Question[] = [];
    for (let index = 0; index < rawQuestions.length; index++) {
      const q = rawQuestions[index];
      const question: Question = {
        ...q,
        id: `q-claude-${Date.now()}-${index}`
      };

      if (config.withImages && q.visualPrompt) {
        try {
          question.image = await generateImage(q.visualPrompt, {
            subject: config.subject,
            grade: config.grade,
            topic: config.topic,
            mainTopic: q.mainTopic,
            subTopic: q.subTopic,
            stimulus: q.stimulus,
            question: q.question,
            questionType: config.questionType,
          });
        } catch (imgErr: any) {
          question.imageError = imgErr?.message || "Gambar gagal dibuat untuk soal ini.";
        }
      }

      questions.push(question);
    }

    return questions;
  } catch (error) {
    console.error("Claude Generation Error:", error);
    throw error;
  }
}

export async function suggestSubTopicsClaude(
  subject: string,
  topic: string,
  grade: string,
  phase: string,
  count: number = 16
): Promise<string[]> {
  const systemPrompt = `Bertindaklah sebagai pakar Kurikulum Merdeka. 
  Output HARUS berupa JSON array of strings. 
  JANGAN sertakan teks lain.`;
  
  const prompt = `Berikan ${count} rekomendasi materi spesifik (sub-topik) yang relevan dan mendalam untuk:
  Mata Pelajaran: ${subject}
  Topik Utama: ${topic}
  Jenjang: ${grade} (${phase})
  
  Aturan penulisan:
  1. Materi harus spesifik dan fokus pada satu kompetensi tertentu.
  2. Sesuai dengan Capaian Pembelajaran (CP) Kurikulum Merdeka.
  3. Kalimat singkat dan padat (2-5 kata).`;

  try {
    const response = await fetch("/api/claude/generate", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ prompt, systemPrompt }),
    });

    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.details || errorData.error || "Gagal menghubungi Claude API");
    }

    const data = await response.json();
    return JSON.parse(data.text);
  } catch (error) {
    console.error("Claude Suggestion Error:", error);
    return [];
  }
}
