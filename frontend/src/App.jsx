import React, { useState, useEffect, useRef } from 'react'
import Webcam from 'react-webcam'
import { Camera, Image as ImageIcon, Video as VideoIcon, RefreshCw, Upload, Sparkles, CheckCircle2, DollarSign } from 'lucide-react'

// Konfigurasi URL Server Backend
const BACKEND_HTTP = 'http://localhost:8000'
const BACKEND_WS = 'ws://localhost:8000/predict/ws'

export default function App() {
  const [activeTab, setActiveTab] = useState('image') // 'image' | 'video' | 'webcam'

  // State Gambar
  const [imgFile, setImgFile] = useState(null)
  const [imgPreview, setImgPreview] = useState(null)
  const [annotatedImg, setAnnotatedImg] = useState(null)
  const [imgLoading, setImgLoading] = useState(false)
  const [imgDetections, setImgDetections] = useState([])
  const [imgTotal, setImgTotal] = useState(0)

  // State Webcam
  const [webcamActive, setWebcamActive] = useState(false)
  const [webcamStreamImg, setWebcamStreamImg] = useState(null)
  const [webcamDetections, setWebcamDetections] = useState([])
  const [webcamTotal, setWebcamTotal] = useState(0)
  const [fps, setFps] = useState(0)

  // State Video
  const [videoFile, setVideoFile] = useState(null)
  const [videoPreview, setVideoPreview] = useState(null)
  const [videoActive, setVideoActive] = useState(false)
  const [videoStreamImg, setVideoStreamImg] = useState(null)
  const [videoDetections, setVideoDetections] = useState([])
  const [videoTotal, setVideoTotal] = useState(0)

  // Refs
  const webcamRef = useRef(null)
  const wsRef = useRef(null)
  const videoRef = useRef(null)
  const canvasRef = useRef(document.createElement('canvas'))
  const streamIntervalRef = useRef(null)
  const lastFrameTimeRef = useRef(performance.now())

  // Stop all streams when tab changes
  useEffect(() => {
    stopWebcam()
    stopVideo()
  }, [activeTab])

  // Clean up on unmount
  useEffect(() => {
    return () => {
      stopWebcam()
      stopVideo()
    }
  }, [])

  // ─────────────────────────────────────────────────────────────────────────────
  // FUNGSI UTAMA: DETEKSI GAMBAR
  // ─────────────────────────────────────────────────────────────────────────────
  const handleImageUpload = (e) => {
    const file = e.target.files[0]
    if (file) {
      setImgFile(file)
      setImgPreview(URL.createObjectURL(file))
      setAnnotatedImg(null)
      setImgDetections([])
      setImgTotal(0)
    }
  }

  const runImageInference = async () => {
    if (!imgFile) return
    setImgLoading(true)
    const formData = new FormData()
    formData.append('file', imgFile)

    try {
      const response = await fetch(`${BACKEND_HTTP}/predict/image`, {
        method: 'POST',
        body: formData,
      })
      const data = await response.json()
      if (data.success) {
        setAnnotatedImg(data.image)
        setImgDetections(data.detections)
        setImgTotal(data.total)
      } else {
        alert('Gagal mendeteksi gambar: ' + (data.error || 'Terjadi kesalahan'))
      }
    } catch (err) {
      alert('Error menghubungi server backend. Pastikan Backend API sudah dijalankan.')
    } finally {
      setImgLoading(false)
    }
  }

  // ─────────────────────────────────────────────────────────────────────────────
  // FUNGSI UTAMA: DETEKSI WEBCAM (LIVE STREAM VIA WEBSOCKET)
  // ─────────────────────────────────────────────────────────────────────────────
  const startWebcam = () => {
    setWebcamActive(true)
    setWebcamStreamImg(null)
    setWebcamDetections([])
    setWebcamTotal(0)

    // Buka koneksi WebSocket ke Backend
    const ws = new WebSocket(BACKEND_WS)
    wsRef.current = ws

    ws.onopen = () => {
      console.log('WebSocket Connection Opened')
      // Jalankan interval pengiriman frame (setiap 150ms / ~7 FPS untuk stabilitas)
      streamIntervalRef.current = setInterval(() => {
        sendWebcamFrame()
      }, 150)
    }

    ws.onmessage = (event) => {
      const response = JSON.parse(event.data)
      if (response.image) {
        setWebcamStreamImg(response.image)
        setWebcamDetections(response.detections || [])
        setWebcamTotal(response.total || 0)

        // Hitung FPS Rendering
        const now = performance.now()
        const currentFps = 1000 / (now - lastFrameTimeRef.current)
        setFps(Math.round(currentFps))
        lastFrameTimeRef.current = now
      }
    }

    ws.onerror = (error) => {
      console.error('WebSocket Error:', error)
    }

    ws.onclose = () => {
      console.log('WebSocket Connection Closed')
      stopWebcam()
    }
  }

  const stopWebcam = () => {
    setWebcamActive(false)
    if (streamIntervalRef.current) {
      clearInterval(streamIntervalRef.current)
      streamIntervalRef.current = null
    }
    if (wsRef.current) {
      if (wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.close()
      }
      wsRef.current = null
    }
  }

  const sendWebcamFrame = () => {
    if (!webcamRef.current || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return

    // Ambil screenshot base64 dari component react-webcam
    const screenshot = webcamRef.current.getScreenshot()
    if (screenshot) {
      wsRef.current.send(JSON.stringify({ image: screenshot }))
    }
  }

  // FUNGSI UTAMA: DETEKSI VIDEO (STREAMING FILE VIDEO LOKAL VIA WEBSOCKET)
  const handleVideoUpload = (e) => {
    const file = e.target.files[0]
    if (file) {
      setVideoFile(file)
      setVideoPreview(URL.createObjectURL(file))
      setVideoStreamImg(null)
      setVideoDetections([])
      setVideoTotal(0)
    }
  }

  const startVideoPrediction = () => {
    if (!videoFile || !videoRef.current) return
    setVideoActive(true)
    videoRef.current.play()

    // Buka koneksi WebSocket ke Backend
    const ws = new WebSocket(BACKEND_WS)
    wsRef.current = ws

    ws.onopen = () => {
      console.log('WebSocket Video Stream Connected')
      streamIntervalRef.current = setInterval(() => {
        sendVideoFrame()
      }, 150) // Ambil frame video setiap 150ms
    }

    ws.onmessage = (event) => {
      const response = JSON.parse(event.data)
      if (response.image) {
        setVideoStreamImg(response.image)
        setVideoDetections(response.detections || [])
        setVideoTotal(response.total || 0)
      }
    }

    ws.onclose = () => {
      stopVideo()
    }
  }

  const stopVideo = () => {
    setVideoActive(false)
    if (videoRef.current) {
      videoRef.current.pause()
    }
    if (streamIntervalRef.current) {
      clearInterval(streamIntervalRef.current)
      streamIntervalRef.current = null
    }
    if (wsRef.current) {
      if (wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.close()
      }
      wsRef.current = null
    }
  }

  const sendVideoFrame = () => {
    if (!videoRef.current || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return

    const video = videoRef.current;
    const canvas = canvasRef.current;

    // Sesuaikan dimensi canvas dengan video
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480

    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)

    // Ekstrak frame sebagai string base64 jpeg
    const dataUrl = canvas.toDataURL('image/jpeg', 0.7) // Kualitas 70% untuk menghemat bandwidth
    wsRef.current.send(JSON.stringify({ image: dataUrl }))
  }

  // Format ke Rupiah
  const formatRupiah = (number) => {
    return new Intl.NumberFormat('id-ID', {
      style: 'currency',
      currency: 'IDR',
      minimumFractionDigits: 0
    }).format(number)
  }

  return (
    <div className="app-container">
      {/* HEADER SECTION */}
      <header style={{ textAlign: 'center', marginBottom: '40px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '12px', marginBottom: '10px' }}>
          <h1 className="glowing-title" style={{ fontSize: '2.5rem', fontWeight: 800, margin: 0 }}>
            Rupiah Detector
          </h1>
        </div>
        <p style={{ color: '#8b9bb4', fontSize: '1.05rem', margin: 0 }}>
          Deteksi uang otomatis secara real-time menggunakan YOLOv8 Oriented Bounding Box & OCR
        </p>
      </header>

      {/* TABS SELECTION */}
      <div style={{ display: 'flex', justifyContent: 'center' }}>
        <div className="tabs-container">
          <button
            className={`tab-btn ${activeTab === 'image' ? 'active' : ''}`}
            onClick={() => setActiveTab('image')}
          >
            <ImageIcon size={18} />
            Gambar
          </button>
          <button
            className={`tab-btn ${activeTab === 'video' ? 'active' : ''}`}
            onClick={() => setActiveTab('video')}
          >
            <VideoIcon size={18} />
            File Video
          </button>
          <button
            className={`tab-btn ${activeTab === 'webcam' ? 'active' : ''}`}
            onClick={() => setActiveTab('webcam')}
          >
            <Camera size={18} />
            Live Webcam
          </button>
        </div>
      </div>

      {/* MAIN CONTAINER */}
      <div className="grid-2col">

        {/* PANEL KIRI: INPUT INTERACTION */}
        <div className="glass-panel" style={{ padding: '24px' }}>
          <h2 style={{ fontSize: '1.25rem', marginBottom: '18px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span>📥</span> Media
          </h2>

          {/* TAB 1: GAMBAR STATIS */}
          {activeTab === 'image' && (
            <div>
              <label className="drop-zone" style={{ display: 'block' }}>
                <input
                  type="file"
                  accept="image/*"
                  style={{ display: 'none' }}
                  onChange={handleImageUpload}
                />
                <Upload style={{ margin: '0 auto 12px auto', color: '#66fcf1' }} size={40} />
                <p style={{ fontWeight: 600, color: '#ffffff', marginBottom: '4px' }}>
                  Pilih atau Drop Gambar Uang
                </p>
                <p style={{ fontSize: '0.85rem', color: '#8b9bb4' }}>
                  Format JPG, PNG, atau WEBP
                </p>
              </label>

              {imgPreview && (
                <div style={{ marginTop: '20px' }}>
                  <p style={{ fontSize: '0.9rem', color: '#8b9bb4', marginBottom: '8px' }}>Preview Asli:</p>
                  <div className="preview-box">
                    <img src={imgPreview} alt="Original Preview" />
                  </div>
                  <button
                    className="btn-neon"
                    style={{ width: '100%', marginTop: '16px' }}
                    onClick={runImageInference}
                    disabled={imgLoading}
                  >
                    {imgLoading ? (
                      <>
                        <RefreshCw className="animate-spin" size={18} />
                        Menganalisis Gambar...
                      </>
                    ) : (
                      <>
                        <Sparkles size={18} />
                        Mulai Deteksi Nominal
                      </>
                    )}
                  </button>
                </div>
              )}
            </div>
          )}

          {/* TAB 2: FILE VIDEO */}
          {activeTab === 'video' && (
            <div>
              <label className="drop-zone" style={{ display: 'block' }}>
                <input
                  type="file"
                  accept="video/*"
                  style={{ display: 'none' }}
                  onChange={handleVideoUpload}
                />
                <Upload style={{ margin: '0 auto 12px auto', color: '#66fcf1' }} size={40} />
                <p style={{ fontWeight: 600, color: '#ffffff', marginBottom: '4px' }}>
                  Pilih atau Drop File Video
                </p>
                <p style={{ fontSize: '0.85rem', color: '#8b9bb4' }}>
                  Format MP4, MOV, atau AVI
                </p>
              </label>

              {videoPreview && (
                <div style={{ marginTop: '20px' }}>
                  <p style={{ fontSize: '0.9rem', color: '#8b9bb4', marginBottom: '8px' }}>Pemutar Video:</p>
                  <div className="preview-box">
                    {/* Video element disembunyikan jika streaming deteksi sedang berjalan */}
                    <video
                      ref={videoRef}
                      src={videoPreview}
                      controls
                      loop
                      muted
                      playsInline
                      style={{ display: videoActive ? 'none' : 'block' }}
                    />

                    {/* Jika aktif, tampilkan frame ber-anotasi yang diterima dari API */}
                    {videoActive && videoStreamImg && (
                      <img src={videoStreamImg} alt="Processed Video Frame" />
                    )}
                    {videoActive && <div className="scan-line"></div>}
                  </div>

                  <div style={{ display: 'flex', gap: '12px', marginTop: '16px' }}>
                    {!videoActive ? (
                      <button
                        className="btn-neon"
                        style={{ flex: 1 }}
                        onClick={startVideoPrediction}
                      >
                        Mulai Analisis Video
                      </button>
                    ) : (
                      <button
                        className="btn-secondary"
                        style={{ flex: 1, borderColor: '#ef4444', color: '#ef4444' }}
                        onClick={stopVideo}
                      >
                        Hentikan Analisis
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* TAB 3: LIVE WEBCAM */}
          {activeTab === 'webcam' && (
            <div style={{ textAlign: 'center' }}>
              <div className="preview-box" style={{ marginBottom: '16px' }}>
                {webcamActive ? (
                  <>
                    {/* Komponen Kamera Asli disembunyikan agar kita bisa merender gambar beranotasi hasil deteksi */}
                    <Webcam
                      audio={false}
                      ref={webcamRef}
                      screenshotFormat="image/jpeg"
                      videoConstraints={{
                        width: 640,
                        height: 480,
                        facingMode: "user"
                      }}
                      style={{ display: 'none' }}
                    />

                    {webcamStreamImg ? (
                      <img src={webcamStreamImg} alt="Annotated Frame" />
                    ) : (
                      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '100%', color: '#8b9bb4' }}>
                        <RefreshCw className="animate-spin" style={{ marginBottom: '12px' }} size={24} />
                        Mempersiapkan Kamera & Menghubungkan WebSocket...
                      </div>
                    )}
                    <div className="scan-line"></div>
                  </>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '100%', color: '#8b9bb4', padding: '20px' }}>
                    <Camera style={{ marginBottom: '12px', color: '#45a29e' }} size={48} />
                    <p style={{ fontWeight: 600, color: '#ffffff', margin: '0 0 4px 0' }}>Kamera Nonaktif</p>
                    <p style={{ fontSize: '0.85rem', margin: 0 }}>Tekan tombol aktifkan di bawah untuk menyalakan webcam</p>
                  </div>
                )}
              </div>

              {!webcamActive ? (
                <button
                  className="btn-neon"
                  style={{ width: '100%' }}
                  onClick={startWebcam}
                >
                  <Camera size={18} />
                  Aktifkan Live Kamera
                </button>
              ) : (
                <button
                  className="btn-secondary"
                  style={{ width: '100%', borderColor: '#ef4444', color: '#ef4444' }}
                  onClick={stopWebcam}
                >
                  Matikan Kamera
                </button>
              )}
            </div>
          )}
        </div>

        {/* PANEL KANAN: OUTPUT HASIL DETEKSI */}
        <div className="glass-panel" style={{ padding: '24px', display: 'flex', flexDirection: 'column' }}>
          <h2 style={{ fontSize: '1.25rem', marginBottom: '18px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span>📊</span> Hasil
          </h2>

          {/* TOTAL COUNTER DISPLAY */}
          <div style={{ background: 'rgba(11, 12, 16, 0.4)', borderRadius: '16px', padding: '20px', border: '1px solid rgba(255, 255, 255, 0.02)', textAlign: 'center', marginBottom: '24px' }}>
            <div className="total-label">Total Uang Terdeteksi</div>
            <div className="total-counter">
              {activeTab === 'image' && formatRupiah(imgTotal)}
              {activeTab === 'video' && formatRupiah(videoTotal)}
              {activeTab === 'webcam' && formatRupiah(webcamTotal)}
            </div>

            {activeTab === 'webcam' && webcamActive && (
              <div style={{ fontSize: '0.8rem', color: '#45a29e', marginTop: '4px', fontWeight: 600 }}>
                Koneksi WebSocket Aktif | {fps} FPS
              </div>
            )}
          </div>

          {/* RENDER DETAILED LIST OF DETECTIONS */}
          <div style={{ flex: 1 }}>
            <p style={{ fontSize: '0.9rem', color: '#8b9bb4', fontWeight: 600, marginBottom: '12px' }}>
              Daftar Uang Kertas:
            </p>

            {/* Tampilkan Daftar Uang Berdasarkan Tab yang Aktif */}
            {activeTab === 'image' && (
              imgDetections.length > 0 ? (
                imgDetections.map((det, idx) => (
                  <div key={idx} className={`detection-item ${det.class}`}>
                    <span style={{ fontWeight: 700, color: '#ffffff' }}>
                      {det.class.toUpperCase().replace('RP', 'Rp ')}
                    </span>
                    <span className="badge-nominal">
                      {(det.confidence * 100).toFixed(1)}% Cocok
                    </span>
                  </div>
                ))
              ) : (
                <div style={{ padding: '30px', textAlign: 'center', color: '#8b9bb4', fontStyle: 'italic', fontSize: '0.9rem' }}>
                  Tidak ada uang terdeteksi. Silakan upload gambar dan klik tombol "Mulai Deteksi".
                </div>
              )
            )}

            {activeTab === 'video' && (
              videoDetections.length > 0 ? (
                videoDetections.map((det, idx) => (
                  <div key={idx} className={`detection-item ${det.class}`}>
                    <span style={{ fontWeight: 700, color: '#ffffff' }}>
                      {det.class.toUpperCase().replace('RP', 'Rp ')}
                    </span>
                    <span className="badge-nominal">
                      {(det.confidence * 100).toFixed(1)}% Cocok
                    </span>
                  </div>
                ))
              ) : (
                <div style={{ padding: '30px', textAlign: 'center', color: '#8b9bb4', fontStyle: 'italic', fontSize: '0.9rem' }}>
                  Menunggu pemutaran video...
                </div>
              )
            )}

            {activeTab === 'webcam' && (
              webcamDetections.length > 0 ? (
                webcamDetections.map((det, idx) => (
                  <div key={idx} className={`detection-item ${det.class}`}>
                    <span style={{ fontWeight: 700, color: '#ffffff' }}>
                      {det.class.toUpperCase().replace('RP', 'Rp ')}
                    </span>
                    <span className="badge-nominal">
                      {(det.confidence * 100).toFixed(1)}% Cocok
                    </span>
                  </div>
                ))
              ) : (
                <div style={{ padding: '30px', textAlign: 'center', color: '#8b9bb4', fontStyle: 'italic', fontSize: '0.9rem' }}>
                  {webcamActive ? 'Dekatkan uang rupiah ke depan kamera Anda...' : 'Kamera tidak aktif.'}
                </div>
              )
            )}
          </div>

          {/* VISUALISASI GAMBAR HASIL (KHUSUS TAB GAMBAR STATIS) */}
          {activeTab === 'image' && annotatedImg && (
            <div style={{ marginTop: '24px' }}>
              <p style={{ fontSize: '0.9rem', color: '#8b9bb4', marginBottom: '8px' }}>Visualisasi Bounding Box (OBB):</p>
              <div className="preview-box">
                <img src={annotatedImg} alt="Annotated Output" />
                <div className="scan-line"></div>
              </div>
            </div>
          )}
        </div>

      </div>

      {/* FOOTER */}
      <footer style={{ marginTop: '60px', textAlign: 'center', borderTop: '1px solid rgba(255, 255, 255, 0.05)', padding: '20px 0', fontSize: '0.85rem', color: '#45a29e' }}>
        Money Detector — YOLOv8-OBB &copy; {new Date().getFullYear()}
      </footer>
    </div>
  )
}
