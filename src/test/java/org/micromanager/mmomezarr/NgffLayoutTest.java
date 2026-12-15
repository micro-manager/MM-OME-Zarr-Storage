package org.micromanager.mmomezarr;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The placement of the OME-NGFF 0.5 metadata on disk (format 1.1): everything under the
 * {@code ome} attribute, {@code dimension_names} on the arrays, and an {@code OME} group that
 * lists the positions of a multi-position dataset. Datasets of format 1.0, which had the
 * OME-NGFF metadata directly in the attributes, must still load.
 */
class NgffLayoutTest {

   private static Map<String, Object> axes(int p, int t) {
      Map<String, Object> a = new LinkedHashMap<>();
      if (p >= 0) {
         a.put("position", p);
      }
      a.put("time", t);
      return a;
   }

   private static short[] frame(int n, int v) {
      short[] px = new short[n];
      Arrays.fill(px, (short) v);
      return px;
   }

   @SuppressWarnings("unchecked")
   private static Map<String, Object> readJson(Path file) throws Exception {
      return JsonUtil.parseObject(new String(Files.readAllBytes(file), StandardCharsets.UTF_8));
   }

   @SuppressWarnings("unchecked")
   private static Map<String, Object> attributes(Path group) throws Exception {
      return (Map<String, Object>) readJson(group.resolve("zarr.json")).get("attributes");
   }

   /** Writes positions 0..numPositions-1 (or a single-position dataset for 0), 2 time points. */
   private static Path write(Path dir, String name, int numPositions) throws Exception {
      OMEZarrStorage store = new OMEZarrStorage(dir.toString(), name, null, null);
      for (int p = 0; p < Math.max(1, numPositions); p++) {
         for (int t = 0; t < 2; t++) {
            store.putImage(frame(16, p * 100 + t), null, axes(numPositions == 0 ? -1 : p, t),
                  false, 16, 4, 4);
         }
      }
      store.finishedWriting();
      store.close();
      return dir.resolve(name + ".ome.zarr");
   }

   @SuppressWarnings("unchecked")
   @Test
   void singlePositionMetadataIsUnderOmeWithDimensionNames(@TempDir Path dir) throws Exception {
      Path root = write(dir, "single", 0);

      Map<String, Object> attrs = attributes(root);
      assertFalse(attrs.containsKey("multiscales"), "no OME-NGFF metadata outside 'ome'");
      Map<String, Object> ome = (Map<String, Object>) attrs.get("ome");
      assertEquals("0.5", ome.get("version"));
      assertTrue(ome.containsKey("multiscales"));
      assertTrue(attrs.containsKey("micro-manager"), "micro-manager namespace stays top-level");

      // Also after the array has been resized for the second time point.
      assertEquals(Arrays.asList("time", "y", "x"),
            readJson(root.resolve("0").resolve("zarr.json")).get("dimension_names"));
   }

   @SuppressWarnings("unchecked")
   @Test
   void multiPositionRootListsItsPositions(@TempDir Path dir) throws Exception {
      Path root = write(dir, "multi", 3);

      Map<String, Object> ome = (Map<String, Object>) attributes(root).get("ome");
      assertEquals("0.5", ome.get("version"));
      assertEquals(3, ((Number) ome.get("bioformats2raw.layout")).intValue());

      Map<String, Object> series = (Map<String, Object>) attributes(root.resolve("OME")).get("ome");
      assertEquals(Arrays.asList("0", "1", "2"), (List<String>) series.get("series"));

      Map<String, Object> image = (Map<String, Object>) attributes(root.resolve("2")).get("ome");
      assertTrue(image.containsKey("multiscales"));
      assertEquals(Arrays.asList("time", "y", "x"),
            readJson(root.resolve("2").resolve("0").resolve("zarr.json")).get("dimension_names"));

      // The OME group is not mistaken for a position on reload.
      OMEZarrStorage reopened = OMEZarrStorage.load(root.toString());
      assertEquals(6, reopened.getAxesSet().size());
      assertArrayEquals(frame(16, 201), (short[]) reopened.getImage(axes(2, 1)).pix);
      reopened.close();
   }

   /** Rewrites a group to format 1.0: the OME-NGFF metadata directly in the attributes. */
   @SuppressWarnings("unchecked")
   private static void downgrade(Path group) throws Exception {
      Path file = group.resolve("zarr.json");
      Map<String, Object> doc = readJson(file);
      Map<String, Object> attrs = (Map<String, Object>) doc.get("attributes");
      Map<String, Object> ome = (Map<String, Object>) attrs.remove("ome");
      ome.remove("version");
      if (ome.containsKey("multiscales")) {
         ((List<Map<String, Object>>) ome.get("multiscales")).get(0).put("version", "0.5");
      }
      Map<String, Object> old = new LinkedHashMap<>(ome);
      old.putAll(attrs);
      doc.put("attributes", old);
      Files.write(file, JsonUtil.toJsonBytes(doc));
   }

   @Test
   void loadsSinglePositionDatasetOfFormat10(@TempDir Path dir) throws Exception {
      Path root = write(dir, "old", 0);
      downgrade(root);

      OMEZarrStorage reopened = OMEZarrStorage.load(root.toString());
      assertEquals(2, reopened.getAxesSet().size());
      assertArrayEquals(frame(16, 1), (short[]) reopened.getImage(axes(-1, 1)).pix);
      reopened.close();
   }

   @Test
   void loadsMultiPositionDatasetOfFormat10(@TempDir Path dir) throws Exception {
      Path root = write(dir, "oldmulti", 2);
      downgrade(root);
      downgrade(root.resolve("0"));
      downgrade(root.resolve("1"));
      Files.delete(root.resolve("OME").resolve("zarr.json"));
      Files.delete(root.resolve("OME"));

      OMEZarrStorage reopened = OMEZarrStorage.load(root.toString());
      assertEquals(4, reopened.getAxesSet().size());
      assertArrayEquals(frame(16, 101), (short[]) reopened.getImage(axes(1, 1)).pix);
      reopened.close();
   }
}
