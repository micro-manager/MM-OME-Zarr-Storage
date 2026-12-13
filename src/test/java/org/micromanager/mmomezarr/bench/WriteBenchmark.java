package org.micromanager.mmomezarr.bench;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import org.micromanager.mmomezarr.Compression;
import org.micromanager.mmomezarr.OMEZarrStorage;
import org.micromanager.mmomezarr.OMEZarrStorageConfig;

/**
 * Throughput benchmark; not a test (run it by hand before and after a performance change).
 *
 * <pre>
 *   mvn -q test-compile dependency:build-classpath -Dmdep.outputFile=target/cp.txt
 *   java -Xmx4g -cp "target/classes;target/test-classes;$(cat target/cp.txt)" \
 *        org.micromanager.mmomezarr.bench.WriteBenchmark &lt;scratch dir&gt; [megabytes per case]
 * </pre>
 *
 * <p>Each case writes 16-bit camera-like frames (a smooth background plus noise, so Blosc/Zstd
 * have realistic work to do) and reports megabytes of raw pixels per second, including finishing
 * the dataset. The first line is a plain sequential file write of the same volume, as a ceiling
 * for what the disk allows. The last case isolates {@link OMEZarrStorage#setMaxResolutionLevel}
 * (the pyramid back-fill path), reporting its own throughput separately from the write path that
 * fills level 0. Results depend on the disk and on what else it is doing; compare runs on the
 * same machine only, and do not compare numbers against the sibling MM-OME-BigTiff-Storage
 * benchmark (different format, different compression library).
 */
public final class WriteBenchmark {

   private static final String META =
         "{\"Camera\":\"Bench\",\"Exposure-ms\":10.0,\"XPositionUm\":1234.5,\"YPositionUm\":-88.25,"
               + "\"ZPositionUm\":12.5,\"ElapsedTime-ms\":123456,\"Binning\":\"1x1\"}";

   private final Path scratch;
   private final long megabytes;

   private WriteBenchmark(Path scratch, long megabytes) {
      this.scratch = scratch;
      this.megabytes = megabytes;
   }

   public static void main(String[] args) throws Exception {
      if (args.length < 1) {
         System.err.println("usage: WriteBenchmark <scratch dir> [megabytes per case]");
         return;
      }
      long mb = args.length > 1 ? Long.parseLong(args[1]) : 2000;
      WriteBenchmark b = new WriteBenchmark(Paths.get(args[0]), mb);
      Files.createDirectories(b.scratch);
      b.rawFileWrite();
      b.planes("2048x2048, 1 level, uncompressed", 2048, 1, Compression.NONE, 0, mb);
      b.planes("2048x2048, 4 levels, uncompressed", 2048, 4, Compression.NONE, 0, mb);
      b.planes("2048x2048, 1 level, Blosc-Zstd", 2048, 1, Compression.BLOSC_ZSTD, 0, mb / 4);
      b.planes("2048x2048, 4 levels, Blosc-Zstd", 2048, 4, Compression.BLOSC_ZSTD, 0, mb / 4);
      b.planes("64x64, 1 level, uncompressed (small-frame overhead)", 64, 1, Compression.NONE,
            0, mb / 20);
      b.planes("2048x2048, chunked 512, 4 levels, uncompressed", 2048, 4, Compression.NONE,
            512, mb / 2);
      b.planes("2048x2048, chunked 512, 4 levels, Blosc-Zstd", 2048, 4, Compression.BLOSC_ZSTD,
            512, mb / 4);
      b.pyramidBackfill("pyramid back-fill, 2048x2048, uncompressed, 1 -> 4 levels", 2048,
            Compression.NONE, 48);
      b.pyramidBackfill("pyramid back-fill, 2048x2048, Blosc-Zstd, 1 -> 4 levels", 2048,
            Compression.BLOSC_ZSTD, 48);
   }

   // -------------------------------------------------------------------------
   // Cases
   // -------------------------------------------------------------------------

   /** A plain sequential write of the same volume: the ceiling the disk allows. */
   private void rawFileWrite() throws IOException {
      Path f = scratch.resolve("raw.bin");
      byte[] frame = new byte[2048 * 2048 * 2];
      new Random(1).nextBytes(frame);
      long frames = megabytes * 1_000_000L / frame.length;
      long t0 = System.nanoTime();
      try (FileChannel ch = FileChannel.open(f, StandardOpenOption.CREATE,
            StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
         for (long i = 0; i < frames; i++) {
            ByteBuffer bb = ByteBuffer.wrap(frame);
            while (bb.hasRemaining()) {
               ch.write(bb);
            }
         }
         ch.force(true);
      }
      report("plain file write (ceiling)", frames, frames * frame.length, t0, t0);
      Files.delete(f);
   }

   /**
    * Square images of {@code size} x {@code size}, one time point per image.
    *
    * @param chunk 0 uses the library default chunking; otherwise a {@code chunk} x {@code chunk}
    *              chunk size, smaller than the image, exercising the multi-chunk-per-image path
    */
   private void planes(String name, int size, int levels, Compression compression, int chunk,
                       long mb) throws Exception {
      Path dir = freshDir();
      short[][] frames = frames(size, size, 8);
      long count = Math.max(8, mb * 1_000_000L / (2L * size * size));
      OMEZarrStorageConfig cfg = new OMEZarrStorageConfig()
            .numResolutionLevels(levels)
            .compression(compression);
      if (chunk > 0) {
         cfg.chunkXY(chunk, chunk);
      }
      long t0 = System.nanoTime();
      OMEZarrStorage s = new OMEZarrStorage(dir.toString(), "bench", null, cfg);
      for (int i = 0; i < count; i++) {
         s.putImage(frames[i % frames.length], META, axes(i), false, 16, size, size);
      }
      long queued = System.nanoTime();
      s.finishedWriting();
      s.checkForWritingException();
      report(name, count, count * 2L * size * size, t0, queued);
      s.closeAndWait();
      deleteTree(dir);
   }

   /**
    * Writes a single-resolution-level dataset of {@code count} images, then measures
    * backfilling it up to 4 levels. {@code count} is fixed rather than scaled from the
    * command-line megabyte budget, since this case measures the back-fill call itself, not the
    * acquisition that precedes it.
    */
   private void pyramidBackfill(String name, int size, Compression compression, long count)
         throws Exception {
      Path dir = freshDir();
      short[][] frames = frames(size, size, 8);
      OMEZarrStorageConfig cfg = new OMEZarrStorageConfig()
            .numResolutionLevels(1)
            .compression(compression);
      OMEZarrStorage s = new OMEZarrStorage(dir.toString(), "bench", null, cfg);
      for (int i = 0; i < count; i++) {
         s.putImage(frames[i % frames.length], META, axes(i), false, 16, size, size);
      }
      s.finishedWriting();
      s.checkForWritingException();

      long t0 = System.nanoTime();
      s.setMaxResolutionLevel(4);
      report(name, count, count * 2L * size * size, t0, t0);
      s.closeAndWait();
      deleteTree(dir);
   }

   // -------------------------------------------------------------------------
   // Helpers
   // -------------------------------------------------------------------------

   private static Map<String, Object> axes(int t) {
      Map<String, Object> a = new LinkedHashMap<>();
      a.put("time", t);
      return a;
   }

   private static void report(String name, long images, long rawBytes, long t0, long queued) {
      long now = System.nanoTime();
      double total = (now - t0) / 1e9;
      System.out.printf("%-62s %7.0f MB/s  %7.0f img/s  (%d images, %.1f s, finish %.1f s)%n",
            name, rawBytes / 1e6 / total, images / total, images, total, (now - queued) / 1e9);
   }

   /** Camera-like frames: a smooth gradient plus a few bits of noise. */
   private static short[][] frames(int w, int h, int count) {
      Random rnd = new Random(42);
      short[][] out = new short[count][w * h];
      for (int f = 0; f < count; f++) {
         for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
               int smooth = 400 + (x * 600) / w + (y * 300) / h;
               out[f][y * w + x] = (short) (smooth + rnd.nextInt(64));
            }
         }
      }
      return out;
   }

   private int caseNumber;

   private Path freshDir() throws IOException {
      Path dir = scratch.resolve("case" + (caseNumber++));
      deleteTree(dir);
      return dir;
   }

   private static void deleteTree(Path dir) throws IOException {
      if (!Files.exists(dir)) {
         return;
      }
      Files.walkFileTree(dir, new SimpleFileVisitor<Path>() {
         @Override
         public FileVisitResult visitFile(Path f, BasicFileAttributes a) throws IOException {
            Files.delete(f);
            return FileVisitResult.CONTINUE;
         }

         @Override
         public FileVisitResult postVisitDirectory(Path d, IOException e) throws IOException {
            Files.delete(d);
            return FileVisitResult.CONTINUE;
         }
      });
   }
}
