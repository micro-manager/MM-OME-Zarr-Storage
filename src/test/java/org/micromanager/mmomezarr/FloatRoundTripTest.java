package org.micromanager.mmomezarr;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/** 32-bit floating point images: written, read back bit for bit, and downsampled. */
class FloatRoundTripTest {

   private static final int W = 8;
   private static final int H = 6;

   private static Map<String, Object> axes(int t, int c) {
      Map<String, Object> a = new LinkedHashMap<>();
      a.put("time", t);
      a.put("channel", c);
      return a;
   }

   /** Values that an integer type could not hold: negative, fractional, large, tiny. */
   private static float[] frame(int t, int c) {
      float[] px = new float[W * H];
      for (int i = 0; i < px.length; i++) {
         px[i] = -3.5f + 0.25f * i + 1000.125f * t + 1.0e-3f * c;
      }
      px[0] = Float.MAX_VALUE;
      px[1] = -Float.MIN_VALUE;
      px[2] = Float.NaN;
      px[3] = Float.NEGATIVE_INFINITY;
      return px;
   }

   @ParameterizedTest
   @EnumSource(Compression.class)
   void floatPixelsRoundTrip(Compression compression, @TempDir Path dir)
         throws Exception {
      OMEZarrStorageConfig config = new OMEZarrStorageConfig().compression(compression);
      OMEZarrStorage store = new OMEZarrStorage(dir.toString(), "f", null, config);
      for (int t = 0; t < 2; t++) {
         for (int c = 0; c < 2; c++) {
            store.putImage(frame(t, c), null, axes(t, c), false, 32, H, W);
         }
      }
      // Readable while the dataset is still being written.
      assertArrayEquals(frame(0, 1), (float[]) store.getImage(axes(0, 1)).pix);
      store.finishedWriting();
      store.checkForWritingException();
      store.close();

      Path root = dir.resolve("f.ome.zarr");
      String arrayJson = new String(
            Files.readAllBytes(root.resolve("0").resolve("zarr.json")), StandardCharsets.UTF_8);
      assertEquals("float32", JsonUtil.parseObject(arrayJson).get("data_type"));

      // Written under the name of the standard codec.
      assertEquals(true, arrayJson.contains("\"bytes\""), arrayJson);
      assertEquals(false, arrayJson.contains("FloatSafeBytesCodec"));

      OMEZarrStorage reopened = OMEZarrStorage.load(root.toString());
      for (int t = 0; t < 2; t++) {
         for (int c = 0; c < 2; c++) {
            OMEZarrImage img = reopened.getImage(axes(t, c));
            assertNotNull(img);
            assertArrayEquals(frame(t, c), (float[]) img.pix);
         }
      }
      reopened.close();
   }

   /** Sharding puts the bytes codec inside the sharding codec; planes span several chunks. */
   @Test
   void floatPixelsRoundTripWithShardingAndSmallChunks(@TempDir Path dir) throws Exception {
      OMEZarrStorageConfig config = new OMEZarrStorageConfig()
            .chunkXY(4, 4).sharding(true, 1)
            // Not the default (zstd): reading sharded zstd data fails, for any pixel type.
            .compression(Compression.BLOSC_ZSTD);
      OMEZarrStorage store = new OMEZarrStorage(dir.toString(), "s", null, config);
      for (int t = 0; t < 3; t++) {
         store.putImage(frame(t, 0), null, axes(t, 0), false, 32, H, W);
      }
      store.finishedWriting();
      store.checkForWritingException();
      store.close();

      OMEZarrStorage reopened = OMEZarrStorage.load(dir.resolve("s.ome.zarr").toString());
      for (int t = 0; t < 3; t++) {
         assertArrayEquals(frame(t, 0), (float[]) reopened.getImage(axes(t, 0)).pix);
      }
      reopened.close();
   }

   /**
    * The float-capable codec must stay local to this library: arrays that zarr-java creates
    * on its own in the same JVM must still be written, described and read as before.
    */
   @Test
   void zarrJavaStillWorksOnItsOwnAfterTheCodecIsInstalled(@TempDir Path dir) throws Exception {
      new org.micromanager.mmomezarr.backend.ZarrJavaBackend(dir.resolve("unused")).close();

      dev.zarr.zarrjava.store.StoreHandle handle =
            new dev.zarr.zarrjava.store.FilesystemStore(dir).resolve("plain");
      dev.zarr.zarrjava.v3.Array array = dev.zarr.zarrjava.v3.Array.create(handle,
            dev.zarr.zarrjava.v3.Array.metadataBuilder()
                  .withShape(4, 4)
                  .withDataType(dev.zarr.zarrjava.v3.DataType.UINT16)
                  .withChunkShape(4, 4)
                  .withFillValue(0)
                  .build());
      short[] px = new short[16];
      java.util.Arrays.fill(px, (short) 513);
      array.write(new long[] {0, 0},
            ucar.ma2.Array.factory(ucar.ma2.DataType.USHORT, new int[] {4, 4}, px));

      String json = new String(Files.readAllBytes(dir.resolve("plain").resolve("zarr.json")),
            StandardCharsets.UTF_8);
      assertEquals(true, json.contains("\"bytes\""), json);
      assertEquals(false, json.contains("BytesCodec"), json);
      ucar.ma2.Array back = dev.zarr.zarrjava.v3.Array.open(handle)
            .read(new long[] {0, 0}, new int[] {4, 4});
      assertArrayEquals(px, (short[]) back.get1DJavaArray(ucar.ma2.DataType.USHORT));
   }

   @Test
   void floatPyramidLevelsAreWritten(@TempDir Path dir) throws Exception {
      OMEZarrStorage store = new OMEZarrStorage(dir.toString(), "p", null, null);
      float[] px = new float[W * H];
      java.util.Arrays.fill(px, 0.75f);
      store.putImage(px, null, axes(0, 0), false, 32, H, W);
      store.setMaxResolutionLevel(2);   // two levels: full resolution and half
      store.finishedWriting();
      store.checkForWritingException();
      store.close();

      OMEZarrStorage reopened = OMEZarrStorage.load(dir.resolve("p.ome.zarr").toString());
      float[] half = (float[]) reopened.getImage(axes(0, 0), 1).pix;
      assertEquals((W / 2) * (H / 2), half.length);
      for (float v : half) {
         assertEquals(0.75f, v);
      }
      reopened.close();
   }
}
