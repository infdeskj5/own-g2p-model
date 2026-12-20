# Running the model on Android

Dependency: `com.microsoft.onnxruntime:onnxruntime-android` (CPU; the int8 model uses only standard
ONNX + `MatMulInteger`/`DynamicQuantizeLinear` ops it supports). Copy the files of the release zip into
`assets/own-g2p/`. The steps are those of `g2p/infer.py`.

```kotlin
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.nio.LongBuffer

class PolyphoneModel(context: android.content.Context, dir: String = "own-g2p") {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val vocab: Map<String, Long>
    private val labels: List<String>
    private val readings: Map<String, List<String>>
    private val columns: Map<String, IntArray>

    init {
        val a = context.assets
        session = env.createSession(a.open("$dir/model.int8.onnx").readBytes(),
            OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) })
        vocab = a.open("$dir/vocab.txt").bufferedReader().readLines()
            .withIndex().associate { (i, t) -> t to i.toLong() }
        labels = a.open("$dir/labels.txt").bufferedReader().readLines().filter { it.isNotBlank() }
        val col = labels.withIndex().associate { (i, p) -> p to i }
        val json = JSONObject(a.open("$dir/readings.json").bufferedReader().readText())
        readings = json.keys().asSequence().associateWith { k ->
            val arr = json.getJSONArray(k); List(arr.length()) { arr.getString(it) }
        }
        columns = readings.filterValues { it.size > 1 }.mapValues { (_, r) -> r.map { col.getValue(it) }.toIntArray() }
    }

    /** One reading per character (code point), null where the table has none. At most 126 characters per call. */
    fun readings(text: String): List<String?> {
        val chars = text.codePoints().toArray().map { String(Character.toChars(it)) }
        require(chars.size <= 126) { "split longer text" }
        val out = MutableList<String?>(chars.size) { readings[chars[it]]?.singleOrNull() }
        if (chars.none { it in columns }) return out
        val ids = LongArray(chars.size + 2)
        ids[0] = 2 // [CLS]
        chars.forEachIndexed { i, c -> ids[i + 1] = vocab[c.lowercase()] ?: 1 } // [UNK]
        ids[ids.size - 1] = 3 // [SEP]
        val shape = longArrayOf(1, ids.size.toLong())
        OnnxTensor.createTensor(env, LongBuffer.wrap(ids), shape).use { input ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(ids.size) { 1 }), shape).use { mask ->
                session.run(mapOf("input_ids" to input, "attention_mask" to mask)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = (res[0].value as Array<Array<FloatArray>>)[0]
                    chars.forEachIndexed { i, c ->
                        val cols = columns[c] ?: return@forEachIndexed
                        val row = logits[i + 1]
                        out[i] = labels[cols.maxBy { row[it] }]
                    }
                }
            }
        }
        return out
    }
}
```

Notes

- Characters outside the Basic Multilingual Plane are one code point each, as in Python; the model's
  positions are code points, not UTF-16 units.
- Readings are citation tones; apply 3-3 sandhi and the 一/不 rules afterwards, as the app does now.
- For text over 126 characters, split at punctuation first.
- The model can also be converted to MNN (`mnnconvert -f ONNX`) if the app keeps using MNN.
