package org.micromanager.mmomezarr;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A reopened dataset is read-only for its source images but must still allow lower-resolution
 * pyramid levels to be added on demand (as NDTiff does), because the viewer requests coarser
 * levels while zooming out. This verifies that adding levels on reopen: does not throw, produces
 * readable new levels, leaves existing level-0 data untouched, preserves the spatial calibration
 * in the multiscales metadata, and persists across a second reopen.
 */
class ReopenAddLevelsTest {

   private static Map<String, Object> tile(int row, int col) {
      Map<String, Object> a = new LinkedHashMap<>();
      a.put("row", row);
      a.put("column", col);
      return a;
   }

   @Test
   void reopenCanAddPyramidLevels(@TempDir Path dir) throws Exception {
      int w = 128;
      int h = 128;
      double pixelUm = 0.25;
      OMEZarrStorageConfig cfg = new OMEZarrStorageConfig()
            .numResolutionLevels(2)
            .pixelSize(pixelUm)
            .spatialUnit("micrometer");
      OMEZarrStorage store = new OMEZarrStorage(dir.toString(), "acq", null, cfg);
      for (int row = 0; row < 2; row++) {
         for (int col = 0; col < 2; col++) {
            short[] px = new short[w * h];
            java.util.Arrays.fill(px, (short) (row * 10 + col + 1));
            store.putImage(px, null, tile(row, col), false, 16, h, w).get();
         }
      }
      store.finishedWriting();
      String location = store.getDiskLocation();
      store.close();

      // Reopen (read-only) and add levels, as the viewer does when zooming out.
      OMEZarrStorage reopened = OMEZarrStorage.load(location);
      assertEquals(2, reopened.getNumResLevels());
      reopened.setMaxResolutionLevel(4);           // must not throw
      assertEquals(4, reopened.getNumResLevels());

      // New levels are readable with the expected downsampled dimensions.
      for (int level = 0; level < 4; level++) {
         OMEZarrImage img = reopened.getImage(tile(1, 1), level);
         assertNotNull(img, "tile missing at level " + level);
         EssentialImageMetadata em = reopened.getEssentialImageMetadata(tile(1, 1), level);
         assertEquals(em.getWidth() * em.getHeight(), ((short[]) img.pix).length,
               "size mismatch at level " + level);
      }
      // Existing level-0 data is untouched.
      short[] lvl0 = (short[]) reopened.getImage(tile(1, 0), 0).pix;
      assertEquals(11, lvl0[0], "level-0 pixel value must be unchanged (row=1,col=0 -> 10+0+1)");
      reopened.close();

      // Calibration preserved and new levels persisted: reopen again and check metadata + reads.
      assertCalibrationScale(java.nio.file.Paths.get(location), pixelUm);
      OMEZarrStorage again = OMEZarrStorage.load(location);
      assertEquals(4, again.getNumResLevels(), "added levels must persist across reopen");
      assertNotNull(again.getImage(tile(0, 0), 3), "level 3 must be readable after second reopen");
      again.close();
   }

   @SuppressWarnings("unchecked")
   private static void assertCalibrationScale(Path root, double expectedPixelUm) throws Exception {
      String json = new String(Files.readAllBytes(root.resolve("zarr.json")));
      Map<String, Object> doc = JsonUtil.parseObject(json);
      Map<String, Object> attrs = (Map<String, Object>) doc.get("attributes");
      Map<String, Object> ome = (Map<String, Object>) attrs.get("ome");
      List<Map<String, Object>> ms = (List<Map<String, Object>>) ome.get("multiscales");
      List<Map<String, Object>> datasets = (List<Map<String, Object>>) ms.get(0).get("datasets");
      List<Map<String, Object>> cts =
            (List<Map<String, Object>>) datasets.get(0).get("coordinateTransformations");
      List<Number> scale = (List<Number>) cts.get(0).get("scale");
      double px = scale.get(scale.size() - 1).doubleValue();
      double py = scale.get(scale.size() - 2).doubleValue();
      assertTrue(Math.abs(px - expectedPixelUm) < 1e-9 && Math.abs(py - expectedPixelUm) < 1e-9,
            "level-0 scale must preserve the original pixel size; got " + py + "," + px);
   }
}
