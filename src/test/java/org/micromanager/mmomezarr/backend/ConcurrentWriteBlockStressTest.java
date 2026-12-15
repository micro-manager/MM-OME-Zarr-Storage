package org.micromanager.mmomezarr.backend;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.micromanager.mmomezarr.Compression;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Investigates whether {@link ZarrJavaBackend#writeBlock} is safe to call concurrently from
 * several threads for distinct, non-overlapping chunks of the same array.
 *
 * <p>{@link ArrayBackend}'s contract only promises safety for a single writer thread with
 * concurrent readers (see its class javadoc) — this is not a guarantee the production code
 * relies on today. This test exists to gather evidence for whether that contract could be
 * safely relaxed, as a prerequisite for parallelizing the encode path the way
 * MM-OME-BigTiff-Storage did (see its {@code encodeExecutor} in {@code OMEBigTiffStorage}).
 *
 * <p>Every chunk gets a unique pixel value baked in, so cross-talk between chunks (a
 * concurrency bug in the codec pipeline, in the native Blosc binding, or in
 * {@link AtomicFilesystemStore}'s directory creation) would show up as wrong data on read-back,
 * not just as an exception. Runs several iterations per codec since native-library races are
 * often intermittent.
 */
class ConcurrentWriteBlockStressTest {

   private static final int CHUNK = 512;
   private static final int GRID = 8; // 8x8 = 64 chunks, several sharing a parent directory
   private static final int ITERATIONS = 5;

   @Test
   void concurrentChunkWritesDoNotCorruptOrCrossContaminate(@TempDir Path dir) throws Exception {
      for (Compression compression : Compression.values()) {
         for (int iter = 0; iter < ITERATIONS; iter++) {
            runOnce(dir.resolve(compression.getId() + "-" + iter), compression);
         }
      }
   }

   private void runOnce(Path root, Compression compression) throws Exception {
      try (ZarrJavaBackend backend = new ZarrJavaBackend(root)) {
         long[] shape = {(long) GRID * CHUNK, (long) GRID * CHUNK};
         int[] chunkShape = {CHUNK, CHUNK};
         backend.createArray("a", "a", shape, chunkShape, null, "uint16", compression.getId(), null);

         int threads = Math.max(2, Math.min(8, Runtime.getRuntime().availableProcessors()));
         ExecutorService pool = Executors.newFixedThreadPool(threads);
         try {
            List<Callable<Void>> tasks = new ArrayList<>();
            for (int r = 0; r < GRID; r++) {
               for (int c = 0; c < GRID; c++) {
                  final long[] offset = {(long) r * CHUNK, (long) c * CHUNK};
                  final short value = (short) (1000 + r * GRID + c);
                  tasks.add(() -> {
                     backend.writeBlock("a", offset, chunkShape, uniform(value));
                     return null;
                  });
               }
            }
            List<Future<Void>> futures = pool.invokeAll(tasks);
            for (Future<Void> f : futures) {
               f.get(); // surfaces any exception from the write, including native-code failures
            }
         } finally {
            pool.shutdown();
         }

         for (int r = 0; r < GRID; r++) {
            for (int c = 0; c < GRID; c++) {
               long[] offset = {(long) r * CHUNK, (long) c * CHUNK};
               short expected = (short) (1000 + r * GRID + c);
               short[] actual = (short[]) backend.readBlock("a", offset, new int[]{CHUNK, CHUNK});
               assertEquals(CHUNK * CHUNK, actual.length,
                     "chunk (" + r + "," + c + ") wrong length, compression=" + compression);
               assertArrayEquals(uniform(expected), actual,
                     "chunk (" + r + "," + c + ") corrupted or cross-contaminated, compression="
                           + compression);
            }
         }
      }
   }

   private static short[] uniform(short value) {
      short[] a = new short[CHUNK * CHUNK];
      java.util.Arrays.fill(a, value);
      return a;
   }
}
