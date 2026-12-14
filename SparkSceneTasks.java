import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import org.apache.spark.api.java.JavaSparkContext;

public final class SparkSceneTasks {
    private SparkSceneTasks() {}

    public static List<String> collect(JavaSparkContext spark, List<String> scenes,
            int partitions, String python, String script) {
        return spark.parallelize(scenes, partitions)
                .mapPartitions(ids -> runPartition(ids, python, script)).collect();
    }

    private static Iterator<String> runPartition(Iterator<String> ids, String python, String script)
            throws Exception {
        Process process = new ProcessBuilder(python, "-X", "utf8", script, "--partition")
                .redirectError(ProcessBuilder.Redirect.INHERIT).start();
        try {
            try (BufferedWriter sink = new BufferedWriter(
                    new OutputStreamWriter(process.getOutputStream(), StandardCharsets.UTF_8))) {
                while (ids.hasNext()) {
                    sink.write(ids.next());
                    sink.newLine();
                }
            }
            List<String> rows = new ArrayList<>();
            try (BufferedReader output = new BufferedReader(
                    new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = output.readLine()) != null) {
                    rows.add(line);
                }
            }
            if (process.waitFor() != 0) {
                throw new IllegalStateException("Python point-cloud processing failed");
            }
            return rows.iterator();
        } finally {
            process.destroy();
        }
    }

    public static List<String> collectBatches(JavaSparkContext spark, List<List<String>> batches,
            String python, String script) {
        return spark.parallelize(batches, batches.size()).mapPartitions(batchesInTask -> {
            if (!batchesInTask.hasNext()) {
                return java.util.Collections.emptyIterator();
            }
            return runPartition(batchesInTask.next().iterator(), python, script);
        }).collect();
    }
}
