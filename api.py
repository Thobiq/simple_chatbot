from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = FastAPI()

# konfigurasi cors
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

dataset = [
    # greetings
    {
        "question": "hallo hai",
        "answer": "hallo, aku Al-Hijrah AI Assistant, ada yang bisa ku bantu?"
    },
    
    # informasi umum & lokasi
    {
        "question": "Apa itu yayasan Al-Hijrah?",
        "answer": "Yayasan Al Hijrah Jember adalah lembaga yang berdedikasi penuh dalam memberikan layanan pendidikan dan pengasuhan anak usia dini yang berkualitas."
    },
    {
        "question": "Apa saja layanan pendidikan yang tersedia di Yayasan Al-Hijrah?",
        "answer": "Yayasan Al-Hijrah memiliki 2 layanan utama, yaitu KB & TK Al-Hijrah serta TPA (Taman Pengasuhan Anak) Al-Hijrah."
    },
    {
        "question": "Di mana lokasi Yayasan Al-Hijrah?",
        "answer": "Lokasinya berada di Jl. Jawa II No.22, Tegal Boto Lor, Sumbersari, Kec. Sumbersari, Kabupaten Jember, Jawa Timur."
    },
    {
        "question": "Siapa narahubung atau contact person yang bisa dihubungi?",
        "answer": "Anda dapat menghubungi Bu Inge di 0895-8067-89928 atau Mom Uci di 0895-8067-89927."
    },

    # kurikulum & konsep pembelajaran tk kb
    {
        "question": "Kurikulum apa yang digunakan di KB-TK Al Hijrah?",
        "answer": "KB-TK Al Hijrah berpedoman pada Kurikulum Merdeka dan Kurikulum khas Al Hijrah."
    },
    {
        "question": "Apa pendekatan pembelajaran yang digunakan?",
        "answer": "Pembelajaran dilaksanakan melalui pendekatan Deep Learning dan Computational Thinking."
    },
    {
        "question": "Apa tujuan dari pendekatan Deep Learning dan Computational Thinking?",
        "answer": "Tujuannya agar anak mampu mengembangkan kemampuan berpikir kritis, memecahkan masalah secara logis, sistematis, dan kreatif sesuai tahapan usianya."
    },
    {
        "question": "Apa saja 3 konsep pembelajaran unggulan di sini?",
        "answer": "Tiga konsep unggulan kami adalah Pembelajaran Multiple Intelegensi, Penanaman Aqidah, dan Kegiatan Ekstrakurikuler."
    },
    {
        "question": "Apa saja jenis kecerdasan dalam pembelajaran Multiple Intelegensi?",
        "answer": "Meliputi kecerdasan Spiritual, Naturalis, Linguistik, Visual, Kinestetik, Logis Matematis, serta Inter & Intra Personal."
    },
    {
        "question": "Bagaimana bentuk kegiatan Penanaman Aqidah?",
        "answer": "Kegiatannya meliputi pembiasaan sholat dhuha berjama'ah, infak dhuha, hafalan hadist/surat pendek/doa, Jumat berkah, pembiasaan sholat fardhu, dan cuci tangan."
    },

    # visi misi kb & tk
    {
        "question": "Apa visi KB & TK Al-Hijrah?",
        "answer": "Mewujudkan pendidikan berkualitas yang berlandaskan nilai-nilai agama dan menumbuhkan cara berpikir kritis sehingga membentuk peserta didik yang berakhlak mulia, kreatif, mandiri, sehat serta mampu berkolaborasi."
    },
    {
        "question": "Sebutkan misi KB & TK Al-Hijrah.",
        "answer": "Misi kami meliputi menanamkan pendidikan agama sejak dini, melatih perilaku islami, membiasakan beribadah, melatih berpikir kritis, mengembangkan kreativitas, menanamkan kemandirian (life skill), pola hidup sehat, serta kemampuan kerjasama dan komunikasi ."
    },

    # eksul & program kb tk
    {
        "question": "Apa saja ekstrakurikuler inti di KB-TK Al Hijrah?",
        "answer": "Ekstrakurikuler inti meliputi Tahfidz, Mewarnai, Tari, English Club, Olympiade (Coming Soon), dan Angklung (Coming Soon)."
    },
    {
        "question": "Apa saja ekstrakurikuler pilihan yang tersedia?",
        "answer": "Terdapat pilihan Drumband dan Color Guard."
    },
    {
        "question": "Apa saja program penunjang di sekolah ini?",
        "answer": "Program penunjang meliputi Tes Multiple Intelegensi, Home Visit, Bimbingan Konseling, Family Gathering, Program Parenting, Makan Sehat Bersama, Manasik Haji, Outbound, Berenang, Cooking Class, Marketday, dan Puncak Tema."
    },

    # jadwal masuk kb & tk
    {
        "question": "Jam berapa jadwal masuk untuk Kelompok Bermain (KB)?",
        "answer": "Untuk KB, jadwalnya hari Senin - Jum'at pukul 08.00 - 10.00 WIB."
    },
    {
        "question": "Jam berapa jadwal masuk untuk TK A dan TK B?",
        "answer": "Untuk TK, jadwalnya hari Senin - Kamis (07.00-11.00) dan hari Jum'at (07.00-10.00)."
    },

    # TPA (taman pengasuhan anak)
    {
        "question": "Apa itu TPA Al-Hijrah?",
        "answer": "TPA Al Hijrah adalah taman pengasuhan yang difungsikan untuk membantu orangtua dalam mengasuh anak."
    },
    {
        "question": "Kapan jadwal layanan TPA?",
        "answer": "Layanan TPA buka hari Senin - Jum'at, pukul 07.00 - 16.00 WIB."
    },
    {
        "question": "Apa saja cakupan layanan TPA?",
        "answer": "Layanan meliputi pendidikan, pengasuhan, dan makan minum sehari-hari."
    },
    {
        "question": "Apa visi dari TPA Al Hijrah?",
        "answer": "Menjadi mitra orangtua dan mendidik generasi yang berlandaskan Iman dan Taqwa."
    },

    # pendaftaran & biaya
    {
        "question": "Kapan waktu pelayanan pendaftaran dibuka?",
        "answer": "Senin - Jum'at (07.00-12.00) dan Sabtu (08.00-10.00)."
    },
    {
        "question": "Kapan Gelombang 1 pendaftaran dibuka?",
        "answer": "Gelombang 1 dibuka Desember 2025 - Februari 2026 dengan biaya formulir Rp50.000."
    },
    {
        "question": "Kapan Gelombang 2 pendaftaran dibuka?",
        "answer": "Gelombang 2 dibuka Maret 2026 - Juli 2026 dengan biaya formulir Rp100.000."
    },
    {
        "question": "Berapa syarat usia untuk masuk KB?",
        "answer": "Usia 3 tahun - 4 tahun."
    },
    {
        "question": "Berapa syarat usia untuk masuk TK?",
         "answer": "Usia 4 tahun - 5 tahun."
    },
    {
        "question": "Apa link formulir pendaftaran online?",
         "answer": "Anda bisa mengisi formulir di: https://kb-tkalhijrah.sch.id/formulir/."
    },
    {
        "question": "Dokumen apa saja yang harus disiapkan untuk mendaftar?",
         "answer": "Dibutuhkan Foto Copy Akta Kelahiran (1 Lembar) dan Foto Copy Kartu Keluarga (1 Lembar)."
    },
    {
        "question": "Berapa biaya SPP untuk KB?",
         "answer": "Pilihan SPP KB per bulan adalah Rp100.000 atau Rp150.000."
    },
    {
        "question": "Berapa biaya SPP untuk TK?",
        "answer": "Pilihan SPP TK per bulan adalah Rp175.000, Rp200.000, atau Rp250.000."
    }
]

df = pd.DataFrame(dataset)

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.strip()

# train model
df['clean_question'] = df['question'].apply(preprocess_text)
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['clean_question'])

# define data format
class ChatRequest(BaseModel):
    question: str

# endpoint API 
@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    user_input = request.question

    # logic Chatbot
    clean_input = preprocess_text(user_input)
    user_vector = vectorizer.transform([clean_input])
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix)

    best_index = np.argmax(similarity_scores)
    best_score = similarity_scores[0, best_index]

    response_text = ""
    if best_score < 0.3:
        response_text = "Maaf, saya kurang paham. Bisa lebih spesifik?"
    else:
        response_text = df.iloc[best_index]['answer']

    return {"response": response_text, "score": float(best_score)}

# run using : uvicorn api:app --reload