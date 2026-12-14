import java.io.*;
import java.net.InetAddress;
import java.util.Locale;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.*;
import org.apache.hadoop.hdfs.ReadStatistics;
import org.apache.hadoop.hdfs.client.HdfsDataInputStream;

public class HDFSPartialProfiler {

    public static void main(String[] args) throws Exception {

        Configuration conf = new Configuration();
        String host = InetAddress.getLocalHost().getHostName();
        byte[] buffer = new byte[1024 * 1024];

        try (
            FileSystem fs = FileSystem.get(conf);
            BufferedReader input = new BufferedReader(
                new InputStreamReader(System.in))
        ) {

            System.out.println("READY");
            System.out.flush();

            String line;

            while ((line = input.readLine()) != null) {

                if (line.equals("STOP"))
                    break;

                String[] parts = line.split("\t");

                Path path = new Path(parts[0]);
                long scheduled = Long.parseLong(parts[1]);

                FileStatus status = fs.getFileStatus(path);

                long offset = Long.parseLong(parts[2]);
                long length = Long.parseLong(parts[3]);

                if (offset < 0 || length <= 0 ||
                    offset + length > status.getLen())
                    throw new IOException("Invalid read range");

                long delay = scheduled - System.currentTimeMillis();

                if (delay > 0)
                    Thread.sleep(delay);

                long startMs = System.currentTimeMillis();
                long startNs = System.nanoTime();

                long bytes = 0;
                long local;
                long remote;

                try (FSDataInputStream in = fs.open(path)) {

                    in.seek(offset);

                    while (bytes < length) {
                        int n = in.read(buffer, 0,
                            (int) Math.min(buffer.length, length - bytes));

                        if (n < 0)
                            throw new EOFException("Incomplete range");

                        bytes += n;
                    }

                    ReadStatistics stats =
                        ((HdfsDataInputStream) in)
                        .getReadStatistics();

                    local = stats.getTotalLocalBytesRead();
                    remote = stats.getRemoteBytesRead();
                }

                double latency =
                    (System.nanoTime() - startNs) / 1000000.0;

                long endMs = System.currentTimeMillis();

                if (bytes != length)
                    throw new IOException("Incomplete read");

                System.out.printf(
                    Locale.ROOT,
                    "%s,%s,%d,%d,%d,%d,%.6f,%d,%d%n",
                    host,
                    path,
                    bytes,
                    status.getReplication(),
                    startMs,
                    endMs,
                    latency,
                    local,
                    remote
                );

                System.out.flush();
            }
        }
    }
}
