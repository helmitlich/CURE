import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import java.nio.file.Files;
import java.nio.file.Paths;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.*;

public class CureDatasetBuilder {

    static final long MIB = 1024L * 1024L;
    static final long GIB = 1024L * MIB;
    static final long BLOCK_SIZE = 128L * MIB;
    static final short RF = 3;
    static final int THREADS = 4;
    static final long SEED = 42L;

    static final Path SOURCE = new Path("/exp/day2/data");
    static final Path DEST = new Path("/cure/input");
    static final Path STAGING = new Path("/cure/staging_dataset");

    static boolean valid(FileStatus s, long size) {
        return s.isFile()
            && s.getLen() == size
            && s.getReplication() == RF
            && s.getBlockSize() == BLOCK_SIZE
            && !s.isErasureCoded();
    }

    static void createFile(FileSystem fs, FileStatus source,
                           long targetSize) throws IOException {

        String name = source.getPath().getName();
        Path dst = new Path(DEST, name);
        Path tmp = new Path(STAGING, name + ".partial");

        if (fs.exists(dst)) {
            if (!valid(fs.getFileStatus(dst), targetSize))
                throw new IOException("Invalid existing file: " + dst);
            return;
        }

        if (fs.exists(tmp) && !fs.delete(tmp, false))
            throw new IOException("Cannot remove partial file: " + tmp);

        byte[] buffer = new byte[1024 * 1024];

        try {
            try (
                FSDataInputStream in = fs.open(source.getPath());
                FSDataOutputStream out = fs.create(
                    tmp, false, buffer.length, RF, BLOCK_SIZE)
            ) {
                long remaining = targetSize;

                while (remaining > 0) {
                    int requested = (int)Math.min(
                        buffer.length, remaining);

                    int n = in.read(buffer, 0, requested);

                    if (n < 0) {
                        in.seek(0);
                        continue;
                    }

                    if (n == 0)
                        throw new IOException("Empty read: " + source.getPath());

                    out.write(buffer, 0, n);
                    remaining -= n;
                }
            }

            if (!valid(fs.getFileStatus(tmp), targetSize))
                throw new IOException("Invalid generated file: " + tmp);

            if (fs.exists(dst) || !fs.rename(tmp, dst))
                throw new IOException("Cannot finalize file: " + dst);

        } catch (IOException e) {
            fs.delete(tmp, false);
            throw e;
        }
    }

    public static void main(String[] args) throws Exception {

        Configuration conf = new Configuration();

        try (FileSystem fs = FileSystem.get(conf)) {

            if (!"hdfs".equals(fs.getUri().getScheme()))
                throw new IOException("Default filesystem is not HDFS");

            FileStatus[] sources = fs.listStatus(SOURCE);

            Arrays.sort(sources, Comparator.comparing(
                s -> s.getPath().getName()));

            if (sources.length != 10000)
                throw new IOException(
                    "Expected 10000 source files, found " + sources.length);

            for (FileStatus s : sources) {
                if (!s.isFile() || s.getLen() <= 0
                        || s.getReplication() != 1)
                    throw new IOException(
                        "Invalid source file: " + s.getPath());
            }

            List<Integer> sizes = new ArrayList<>();

            int[] classes = {16, 32, 64, 128, 256};
            int[] counts = {2000, 2000, 4500, 1000, 500};

            for (int i = 0; i < classes.length; i++)
                for (int j = 0; j < counts[i]; j++)
                    sizes.add(classes[i]);

            Collections.shuffle(sizes, new Random(SEED));

            fs.mkdirs(DEST);
            fs.mkdirs(STAGING);

            Map<String, Long> expected = new HashMap<>();

            for (int i = 0; i < sources.length; i++)
                expected.put(
                    sources[i].getPath().getName(),
                    sizes.get(i) * MIB);

            Set<String> completed = new HashSet<>();
            long completedBytes = 0;

            for (FileStatus s : fs.listStatus(DEST)) {

                String name = s.getPath().getName();
                Long size = expected.get(name);

                if (size == null || !valid(s, size))
                    throw new IOException(
                        "Unexpected destination file: " + s.getPath());

                completed.add(name);
                completedBytes += s.getLen();
            }

            long totalBytes = 625L * GIB;
            long requiredBytes = RF * (totalBytes - completedBytes);
            long availableBytes = fs.getStatus(DEST).getRemaining();

            System.out.printf(
                "Available HDFS space: %.2f GiB%n",
                availableBytes / (double)GIB);

            System.out.printf(
                "Required HDFS space: %.2f GiB%n",
                requiredBytes / (double)GIB);

            if (availableBytes < requiredBytes + 50L * GIB)
                throw new IOException("Insufficient HDFS space");

            try (BufferedWriter writer = Files.newBufferedWriter(
                    Paths.get("results/dataset_cure_plan.csv"))) {

                writer.write(
                    "file_name,source_path,hdfs_path,size_bytes,size_mib,rf");
                writer.newLine();

                for (int i = 0; i < sources.length; i++) {

                    String name = sources[i].getPath().getName();

                    writer.write(String.format(
                        Locale.ROOT,
                        "%s,%s,%s,%d,%d,%d",
                        name,
                        sources[i].getPath(),
                        new Path(DEST, name),
                        sizes.get(i) * MIB,
                        sizes.get(i),
                        RF));

                    writer.newLine();
                }
            }

            System.out.println("Source: " + SOURCE);
            System.out.println("Destination: " + DEST);
            System.out.println("Files: " + sources.length);
            System.out.println("Already completed: " + completed.size());
            System.out.println("Threads: " + THREADS);
            System.out.println("Random seed: " + SEED);

            AtomicInteger next = new AtomicInteger(0);
            AtomicInteger done = new AtomicInteger(completed.size());
            AtomicBoolean failed = new AtomicBoolean(false);

            ExecutorService pool =
                Executors.newFixedThreadPool(THREADS);

            List<Future<Void>> jobs = new ArrayList<>();

            long start = System.currentTimeMillis();

            for (int w = 0; w < THREADS; w++) {

                jobs.add(pool.submit(() -> {

                    try {
                        while (!failed.get()) {

                            int i = next.getAndIncrement();

                            if (i >= sources.length)
                                break;

                            String name = sources[i].getPath().getName();

                            if (completed.contains(name))
                                continue;

                            createFile(
                                fs,
                                sources[i],
                                sizes.get(i) * MIB);

                            int n = done.incrementAndGet();

                            if (n % 100 == 0 || n == sources.length) {

                                double elapsed =
                                    (System.currentTimeMillis() - start)
                                    / 1000.0;

                                System.out.printf(
                                    "Progress: %d/%d (%.1f%%) | Elapsed: %.1f s%n",
                                    n, sources.length,
                                    100.0 * n / sources.length,
                                    elapsed);
                            }
                        }

                        return null;

                    } catch (Exception e) {
                        failed.set(true);
                        throw e;
                    }
                }));
            }

            pool.shutdown();

            Exception error = null;

            for (Future<Void> job : jobs) {
                try {
                    job.get();
                } catch (ExecutionException e) {
                    error = e;
                }
            }

            if (error != null)
                throw error;

            FileStatus[] generated = fs.listStatus(DEST);

            if (generated.length != sources.length)
                throw new IOException("Incorrect final file count");

            long finalBytes = 0;

            for (FileStatus s : generated) {

                Long size = expected.get(s.getPath().getName());

                if (size == null || !valid(s, size))
                    throw new IOException(
                        "Final validation failed: " + s.getPath());

                finalBytes += s.getLen();
            }

            if (finalBytes != totalBytes)
                throw new IOException("Incorrect final dataset size");

            if (fs.listStatus(STAGING).length == 0)
                fs.delete(STAGING, false);

            System.out.println("DATASET CREATION COMPLETED");
            System.out.println("Total files: " + generated.length);
            System.out.println("Total bytes: " + finalBytes);
            System.out.println("Replication factor: " + RF);
            System.out.println("Manifest: results/dataset_cure_plan.csv");
        }
    }
}
