package com.example.segmentation

import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File
import java.io.InputStream
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG      = "SegmentationApp"
        private const val MAX_SIZE = 1024  // limitar imagens grandes para não dar OOM
    }

    // ─── Views ────────────────────────────────────────────────────────────
    private lateinit var imageViewOriginal: ImageView
    private lateinit var imageViewOverlay:  ImageView
    private lateinit var btnSelectImage:    Button
    private lateinit var btnRunInference:   Button
    private lateinit var progressBar:       ProgressBar
    private lateinit var tvStatus:          TextView
    private lateinit var tvMetrics:         TextView

    // ─── Estado ───────────────────────────────────────────────────────────
    private var currentBitmap:  Bitmap? = null
    private var cameraImageUri: Uri?    = null
    private var classifier:     SegmentationClassifier? = null
    private val inferenceExecutor = Executors.newSingleThreadExecutor()

    // ─── Permissão câmera ─────────────────────────────────────────────────
    private val requestCameraPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) openCamera()
            else toast("Permissão de câmera negada. Libere em Configurações > Apps.")
        }

    // ─── Resultado câmera ─────────────────────────────────────────────────
    private val cameraLauncher =
        registerForActivityResult(ActivityResultContracts.TakePicture()) { success ->
            if (!success) {
                setStatus("Foto cancelada.")
                return@registerForActivityResult
            }
            val uri = cameraImageUri ?: return@registerForActivityResult
            loadImageFromUri(uri)
        }

    // ─── Resultado galeria ────────────────────────────────────────────────
    // IMPORTANTE: GetContent NÃO precisa de permissão — o sistema já concede
    // acesso ao URI selecionado pelo usuário automaticamente.
    private val galleryLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            if (uri == null) {
                setStatus("Nenhuma imagem selecionada.")
                return@registerForActivityResult
            }
            // Persistir permissão de leitura do URI para evitar
            // SecurityException ao acessar depois
            try {
                contentResolver.takePersistableUriPermission(
                    uri,
                    android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
            } catch (e: Exception) {
                // Alguns provedores não suportam — sem problema, URI ainda funciona
                Log.w(TAG, "takePersistableUriPermission falhou (normal): ${e.message}")
            }
            loadImageFromUri(uri)
        }

    // ─── Lifecycle ────────────────────────────────────────────────────────

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()

        try {
            classifier = SegmentationClassifier(this)
            setStatus("Selecione uma imagem para começar.")
        } catch (e: Exception) {
            Log.e(TAG, "Erro ao carregar modelo", e)
            setStatus("❌ Erro ao carregar model.tflite.\nVerifique a pasta assets.")
            btnSelectImage.isEnabled  = false
            btnRunInference.isEnabled = false
            return
        }

        btnSelectImage.setOnClickListener  { showImageSourceDialog() }
        btnRunInference.setOnClickListener { runSegmentation() }
        btnRunInference.isEnabled = false
    }

    override fun onDestroy() {
        super.onDestroy()
        classifier?.close()
        inferenceExecutor.shutdown()
    }

    // ─── Seleção de imagem ────────────────────────────────────────────────

    private fun showImageSourceDialog() {
        AlertDialog.Builder(this)
            .setTitle("Selecionar imagem")
            .setItems(arrayOf("📷  Câmera", "🖼️  Galeria")) { _, which ->
                when (which) {
                    0 -> checkAndOpenCamera()
                    1 -> galleryLauncher.launch("image/*")  // galeria não precisa de permissão
                }
            }
            .show()
    }

    private fun checkAndOpenCamera() {
        val perm = android.Manifest.permission.CAMERA
        if (ContextCompat.checkSelfPermission(this, perm) == PackageManager.PERMISSION_GRANTED)
            openCamera()
        else
            requestCameraPermission.launch(perm)
    }

    private fun openCamera() {
        try {
            val file = File.createTempFile("seg_", ".jpg", cacheDir)
            cameraImageUri = FileProvider.getUriForFile(
                this, "${packageName}.provider", file
            )
            cameraImageUri?.let { cameraLauncher.launch(it) }
        } catch (e: Exception) {
            Log.e(TAG, "Erro ao abrir câmera", e)
            toast("Erro ao abrir câmera: ${e.message}")
        }
    }

    // ─── Carregamento de imagem robusto ───────────────────────────────────

    /**
     * Carrega URI → Bitmap em background thread para não travar a UI.
     * Corrige rotação EXIF e limita tamanho máximo.
     */
    private fun loadImageFromUri(uri: Uri) {
        setStatus("⏳ Carregando imagem…")
        setLoading(true)

        inferenceExecutor.execute {
            try {
                val bitmap = decodeBitmapFromUri(uri)
                runOnUiThread {
                    loadBitmap(bitmap)
                    setLoading(false)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Erro ao carregar URI: $uri", e)
                runOnUiThread {
                    setLoading(false)
                    setStatus("❌ Erro ao carregar imagem.")
                    toast("Erro: ${e.message}")
                }
            }
        }
    }

    /**
     * Decodifica o bitmap com:
     * - Limite de tamanho (evita OOM com fotos de 12MP+)
     * - Correção de rotação EXIF (câmera salva rotacionada)
     * - Compatibilidade API 24 ao 36
     */
    private fun decodeBitmapFromUri(uri: Uri): Bitmap {
        // Primeiro passo: descobrir dimensões sem carregar tudo na memória
        val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, options)
        }

        // Calcular fator de downscale para não estourar memória
        val sampleSize = calculateSampleSize(options.outWidth, options.outHeight, MAX_SIZE)

        // Segundo passo: decodificar com downscale
        val decodeOptions = BitmapFactory.Options().apply {
            inSampleSize    = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }

        val bitmap = contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, decodeOptions)
        } ?: throw Exception("Não foi possível abrir o arquivo de imagem.")

        // Corrigir rotação EXIF (fotos da galeria frequentemente chegam rotacionadas)
        return correctRotation(bitmap, uri)
    }

    private fun calculateSampleSize(width: Int, height: Int, maxSize: Int): Int {
        var sampleSize = 1
        if (width > maxSize || height > maxSize) {
            val halfW = width  / 2
            val halfH = height / 2
            while (halfW / sampleSize >= maxSize && halfH / sampleSize >= maxSize) {
                sampleSize *= 2
            }
        }
        return sampleSize
    }

    private fun correctRotation(bitmap: Bitmap, uri: Uri): Bitmap {
        return try {
            val stream: InputStream = contentResolver.openInputStream(uri) ?: return bitmap
            val exif = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N)
                ExifInterface(stream)
            else
                return bitmap

            val orientation = exif.getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
            val degrees = when (orientation) {
                ExifInterface.ORIENTATION_ROTATE_90  -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
            if (degrees == 0f) bitmap
            else {
                val matrix = Matrix().apply { postRotate(degrees) }
                Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Não foi possível ler EXIF: ${e.message}")
            bitmap
        }
    }

    // ─── Inferência ───────────────────────────────────────────────────────

    private fun runSegmentation() {
        val bmp = currentBitmap ?: run {
            toast("Selecione uma imagem primeiro.")
            return
        }
        val cls = classifier ?: run {
            toast("Modelo não carregado.")
            return
        }

        setLoading(true)
        setStatus("⏳ Executando segmentação…")
        tvMetrics.text = ""

        inferenceExecutor.execute {
            try {
                val startMs = System.currentTimeMillis()
                val result  = cls.segment(bmp)
                val timeMs  = System.currentTimeMillis() - startMs

                // Calcular distribuição de pixels por classe
                val stats   = result.classStats
                val total   = stats.values.sum().toFloat()
                val petPct  = (stats[0] ?: 0) / total * 100f
                val bgPct   = (stats[1] ?: 0) / total * 100f
                val edgePct = (stats[2] ?: 0) / total * 100f

                val metricsText = buildString {
                    appendLine("━━━━━━━━━━━━━━━━━━━━━━━━")
                    appendLine("⏱  Tempo de inferência: ${timeMs} ms")
                    appendLine("━━━━━━━━━━━━━━━━━━━━━━━━")
                    appendLine("📊 Distribuição da máscara:")
                    appendLine("   🔴 Pet:      ${"%.1f".format(petPct)}%")
                    appendLine("   🔵 Fundo:    ${"%.1f".format(bgPct)}%")
                    appendLine("   🟡 Contorno: ${"%.1f".format(edgePct)}%")
                    appendLine("━━━━━━━━━━━━━━━━━━━━━━━━")

                    // Diagnóstico automático
                    when {
                        petPct > 50f -> appendLine("✅ Pet bem identificado na imagem.")
                        petPct > 20f -> appendLine("⚠️  Pet parcialmente identificado.")
                        else         -> appendLine("❌ Pet pouco visível — tente centralizar o animal.")
                    }
                }

                runOnUiThread {
                    imageViewOverlay.setImageBitmap(result.overlay)
                    setStatus("✅ Segmentação concluída!")
                    tvMetrics.text = metricsText
                    setLoading(false)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Erro na inferência", e)
                runOnUiThread {
                    setStatus("❌ Erro na inferência.")
                    toast("Erro: ${e.message}")
                    setLoading(false)
                }
            }
        }
    }

    // ─── Helpers ──────────────────────────────────────────────────────────

    private fun loadBitmap(bitmap: Bitmap) {
        currentBitmap = bitmap
        imageViewOriginal.setImageBitmap(bitmap)
        imageViewOverlay.setImageResource(android.R.color.transparent)
        tvMetrics.text = ""
        btnRunInference.isEnabled = true
        setStatus("✅ Imagem carregada (${bitmap.width}×${bitmap.height}px).\nToque em Executar Segmentação.")
    }

    private fun setLoading(loading: Boolean) {
        progressBar.visibility    = if (loading) View.VISIBLE else View.GONE
        btnRunInference.isEnabled = !loading
        btnSelectImage.isEnabled  = !loading
    }

    private fun bindViews() {
        imageViewOriginal = findViewById(R.id.imageViewOriginal)
        imageViewOverlay  = findViewById(R.id.imageViewOverlay)
        btnSelectImage    = findViewById(R.id.btnSelectImage)
        btnRunInference   = findViewById(R.id.btnRunInference)
        progressBar       = findViewById(R.id.progressBar)
        tvStatus          = findViewById(R.id.tvStatus)
        tvMetrics         = findViewById(R.id.tvMetrics)
    }

    private fun setStatus(msg: String) { tvStatus.text = msg }
    private fun toast(msg: String) =
        Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
}