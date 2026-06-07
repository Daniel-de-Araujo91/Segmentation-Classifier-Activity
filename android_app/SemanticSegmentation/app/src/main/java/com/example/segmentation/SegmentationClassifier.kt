package com.example.segmentation

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * SegmentationClassifier
 *
 * Modelo: Input [1,128,128,3] float32 NHWC / Output [1,128,128,3] float32 NHWC
 */
class SegmentationClassifier(context: Context) {

    companion object {
        private const val TAG         = "SegmentClassifier"
        private const val MODEL_FILE  = "model.tflite"
        private const val IMG_SIZE    = 128
        private const val NUM_CLASSES = 3
        private const val ALPHA       = 0.55f

        private val CLASS_COLORS = intArrayOf(
            Color.argb(200, 255, 80,  80),   // 0 – pet      (vermelho)
            Color.argb(200, 80,  120, 200),  // 1 – fundo    (azul)
            Color.argb(200, 255, 220,  50),  // 2 – contorno (amarelo)
        )
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD  = floatArrayOf(0.229f, 0.224f, 0.225f)
    }

    private val interpreter: Interpreter

    init {
        val opts = Interpreter.Options().apply { numThreads = 4 }
        interpreter = Interpreter(loadModelFile(context), opts)
        Log.d(TAG, "Input  shape: ${interpreter.getInputTensor(0).shape().toList()}")
        Log.d(TAG, "Output shape: ${interpreter.getOutputTensor(0).shape().toList()}")
    }

    // ─── API pública ──────────────────────────────────────────────────────

    fun segment(sourceBitmap: Bitmap): Result {
        val argbBmp = ensureArgb8888(sourceBitmap)
        val resized  = Bitmap.createScaledBitmap(argbBmp, IMG_SIZE, IMG_SIZE, true)
        val input    = bitmapToByteBuffer(resized)

        // Output NHWC: [1, H, W, C]
        val output = Array(1) {
            Array(IMG_SIZE) { Array(IMG_SIZE) { FloatArray(NUM_CLASSES) } }
        }

        interpreter.run(input, output)

        val (maskBitmap, classStats) = outputToMask(output[0])
        val overlayBitmap = overlayMask(argbBmp, maskBitmap)

        return Result(
            original   = argbBmp,
            mask       = maskBitmap,
            overlay    = overlayBitmap,
            classStats = classStats
        )
    }

    fun close() = interpreter.close()

    // ─── Helpers privados ─────────────────────────────────────────────────

    private fun ensureArgb8888(bmp: Bitmap): Bitmap =
        if (bmp.config == Bitmap.Config.ARGB_8888) bmp
        else bmp.copy(Bitmap.Config.ARGB_8888, false)

    /** Bitmap → ByteBuffer float32 NHWC normalizado. */
    private fun bitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val buf = ByteBuffer
            .allocateDirect(1 * IMG_SIZE * IMG_SIZE * 3 * 4)
            .order(ByteOrder.nativeOrder())

        val pixels = IntArray(IMG_SIZE * IMG_SIZE)
        bitmap.getPixels(pixels, 0, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE)

        // NHWC: para cada pixel escrever R, G, B normalizados
        for (pixel in pixels) {
            buf.putFloat((Color.red(pixel)   / 255f - MEAN[0]) / STD[0])
            buf.putFloat((Color.green(pixel) / 255f - MEAN[1]) / STD[1])
            buf.putFloat((Color.blue(pixel)  / 255f - MEAN[2]) / STD[2])
        }
        buf.rewind()
        return buf
    }

    /**
     * output[H][W][C] → argmax por pixel → Bitmap colorido.
     * Retorna também contagem de pixels por classe para estatísticas.
     */
    private fun outputToMask(output: Array<Array<FloatArray>>): Pair<Bitmap, Map<Int, Int>> {
        val pixels     = IntArray(IMG_SIZE * IMG_SIZE)
        val classCount = mutableMapOf(0 to 0, 1 to 0, 2 to 0)

        for (h in 0 until IMG_SIZE) {
            for (w in 0 until IMG_SIZE) {
                val scores = output[h][w]
                var maxVal = Float.NEGATIVE_INFINITY
                var maxCls = 0
                for (c in scores.indices) {
                    if (scores[c] > maxVal) { maxVal = scores[c]; maxCls = c }
                }
                val cls = maxCls.coerceIn(0, NUM_CLASSES - 1)
                pixels[h * IMG_SIZE + w] = CLASS_COLORS[cls]
                classCount[cls] = (classCount[cls] ?: 0) + 1
            }
        }

        val bmp = Bitmap.createBitmap(IMG_SIZE, IMG_SIZE, Bitmap.Config.ARGB_8888)
        bmp.setPixels(pixels, 0, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE)
        return Pair(bmp, classCount)
    }

    private fun overlayMask(original: Bitmap, mask: Bitmap): Bitmap {
        val w          = original.width
        val h          = original.height
        val scaledMask = Bitmap.createScaledBitmap(mask, w, h, false)
        val result     = original.copy(Bitmap.Config.ARGB_8888, true)

        val origPx = IntArray(w * h)
        val maskPx = IntArray(w * h)
        result.getPixels(origPx, 0, w, 0, 0, w, h)
        scaledMask.getPixels(maskPx, 0, w, 0, 0, w, h)

        for (i in origPx.indices) {
            val a = Color.alpha(maskPx[i]) / 255f
            if (a > 0f) origPx[i] = blend(origPx[i], maskPx[i], a * ALPHA)
        }
        result.setPixels(origPx, 0, w, 0, 0, w, h)
        return result
    }

    private fun blend(dst: Int, src: Int, a: Float): Int {
        val r = (Color.red(src)   * a + Color.red(dst)   * (1 - a)).toInt()
        val g = (Color.green(src) * a + Color.green(dst) * (1 - a)).toInt()
        val b = (Color.blue(src)  * a + Color.blue(dst)  * (1 - a)).toInt()
        return Color.argb(255, r.coerceIn(0,255), g.coerceIn(0,255), b.coerceIn(0,255))
    }

    private fun loadModelFile(context: Context): MappedByteBuffer {
        val fd      = context.assets.openFd(MODEL_FILE)
        val stream  = FileInputStream(fd.fileDescriptor)
        val channel = stream.channel
        return channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
    }

    data class Result(
        val original:   Bitmap,
        val mask:       Bitmap,
        val overlay:    Bitmap,
        val classStats: Map<Int, Int>   // classe → contagem de pixels
    )
}