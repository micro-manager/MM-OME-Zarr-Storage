package org.micromanager.mmomezarr;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Sharded datasets: chunks of 4 x 4 pixels in planes of 10 x 7, so that planes span several
 * chunks and the chunks at the edges are partial. A shard can not be larger than the plane:
 * along y only one whole chunk fits, along x two.
 */
class ShardingTest {

   private static final int W = 10;
   private static final int H = 7;
   private static final int CHUNK = 4;
   private static final int NUM_T = 3;

   private static Map<String, Object> axes(int t) {
      Map<String, Object> a = new LinkedHashMap<>();
      a.put("time", t);
      return a;
   }

   /** Incompressible enough that every chunk is different: value = 1000 t + 10 y + x. */
   private static short[] frame(int t) {
      short[] px = new short[W * H];
      for (int y = 0; y < H; y++) {
         for (int x = 0; x < W; x++) {
            px[y * W + x] = (short) (1000 * t + 10 * y + x);
         }
      }
      return px;
   }

   private static Path write(Path dir, String name, Compression compression,
                             int chunksPerShard) throws Exception {
      OMEZarrStorageConfig config = new OMEZarrStorageConfig()
            .chunkXY(CHUNK, CHUNK).sharding(true, chunksPerShard).compression(compression);
      OMEZarrStorage store = new OMEZarrStorage(dir.toString(), name, null, config);
      for (int t = 0; t < NUM_T; t++) {
         store.putImage(frame(t), null, axes(t), false, 16, H, W);
      }
      // Readable while the dataset is still being written.
      assertArrayEquals(frame(1), (short[]) store.getImage(axes(1)).pix);
      store.finishedWriting();
      store.checkForWritingException();
      store.close();
      return dir.resolve(name + ".ome.zarr");
   }

   private static void assertReadsBack(Path root) throws Exception {
      OMEZarrStorage reopened = OMEZarrStorage.load(root.toString());
      for (int t = 0; t < NUM_T; t++) {
         assertArrayEquals(frame(t), (short[]) reopened.getImage(axes(t)).pix);
      }
      reopened.close();
   }

   @SuppressWarnings("unchecked")
   private static void assertLayout(Path root, int chunksPerShard) throws Exception {
      Map<String, Object> array = JsonUtil.parseObject(new String(
            Files.readAllBytes(root.resolve("0").resolve("zarr.json")), StandardCharsets.UTF_8));
      // The chunk grid of the array is made of shards ...
      int shardY = CHUNK * Math.min(chunksPerShard, H / CHUNK);
      int shardX = CHUNK * Math.min(chunksPerShard, W / CHUNK);
      Map<String, Object> grid = (Map<String, Object>) array.get("chunk_grid");
      assertEquals(Arrays.asList(1, shardY, shardX),
            ((Map<String, Object>) grid.get("configuration")).get("chunk_shape"));
      // ... which the sharding codec divides into the chunks.
      List<Map<String, Object>> codecs = (List<Map<String, Object>>) array.get("codecs");
      assertEquals(1, codecs.size());
      assertEquals("sharding_indexed", codecs.get(0).get("name"));
      assertEquals(Arrays.asList(1, CHUNK, CHUNK),
            ((Map<String, Object>) codecs.get(0).get("configuration")).get("chunk_shape"));

      // One file per shard.
      long expectedFiles =
            (long) NUM_T * ((H + shardY - 1) / shardY) * ((W + shardX - 1) / shardX);
      try (Stream<Path> files = Files.walk(root.resolve("0").resolve("c"))) {
         assertEquals(expectedFiles, files.filter(Files::isRegularFile).count());
      }
   }

   @ParameterizedTest
   @EnumSource(Compression.class)
   void oneChunkPerShard(Compression compression, @TempDir Path dir) throws Exception {
      Path root = write(dir, "one", compression, 1);
      assertLayout(root, 1);
      assertReadsBack(root);
   }

   @ParameterizedTest
   @EnumSource(Compression.class)
   void severalChunksPerShard(Compression compression, @TempDir Path dir) throws Exception {
      Path root = write(dir, "several", compression, 2);
      assertLayout(root, 2);
      assertReadsBack(root);
   }

   /** Pyramid levels are smaller planes, with their own (smaller) shards. */
   @Test
   void pyramidLevelsOfAShardedDataset(@TempDir Path dir) throws Exception {
      OMEZarrStorageConfig config = new OMEZarrStorageConfig()
            .chunkXY(CHUNK, CHUNK).sharding(true, 2);
      OMEZarrStorage store = new OMEZarrStorage(dir.toString(), "pyr", null, config);
      short[] px = new short[W * H];
      Arrays.fill(px, (short) 321);
      store.putImage(px, null, axes(0), false, 16, H, W);
      store.setMaxResolutionLevel(3);
      store.finishedWriting();
      store.checkForWritingException();
      store.close();

      OMEZarrStorage reopened = OMEZarrStorage.load(dir.resolve("pyr.ome.zarr").toString());
      assertEquals(3, reopened.getNumResLevels());
      for (int level = 0; level < 3; level++) {
         short[] back = (short[]) reopened.getImage(axes(0), level).pix;
         int round = (1 << level) - 1;   // odd sizes are rounded up when halved
         assertEquals(((W + round) >> level) * ((H + round) >> level), back.length);
         for (short v : back) {
            assertEquals(321, v);
         }
      }
      reopened.close();
   }

   /** Left in target/ for an independent reader (see verify_zarr.py). */
   @Test
   void writesFixtureForIndependentReaders() throws Exception {
      Path target = Paths.get("target");
      Path root = target.resolve("verify-sharded.ome.zarr");
      if (Files.exists(root)) {
         try (Stream<Path> files = Files.walk(root)) {
            files.sorted(java.util.Comparator.reverseOrder()).forEach(p -> p.toFile().delete());
         }
      }
      assertEquals(root, write(target, "verify-sharded", Compression.ZSTD, 2));
      assertReadsBack(root);
   }
}
