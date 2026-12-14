package org.micromanager.mmomezarr;

import org.junit.jupiter.api.Test;
import org.micromanager.mmomezarr.metadata.NgffMetadataBuilder;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NgffMetadataBuilderTest {

   @SuppressWarnings("unchecked")
   @Test
   void emitsOneDatasetPerLevelWithScaledTransforms() {
      List<AxisInfo> axes = Arrays.asList(
            AxisInfo.builder("time").type(DimensionType.TIME).scale(2.0).unit("second").build(),
            AxisInfo.builder("channel").type(DimensionType.CHANNEL).build());

      Map<String, Object> attrs = NgffMetadataBuilder.buildImageAttributes(
            axes, 0.1, 0.1, "micrometer", 3, PixelType.GRAY16);

      // OME-NGFF 0.5: everything is under "ome", which carries the version.
      Map<String, Object> ome = (Map<String, Object>) attrs.get("ome");
      assertEquals(Version.NGFF_VERSION, ome.get("version"));
      assertEquals(ome, NgffMetadataBuilder.omeMetadata(attrs));
      List<Map<String, Object>> ms = (List<Map<String, Object>>) ome.get("multiscales");
      Map<String, Object> m = ms.get(0);
      assertNull(m.get("version"));

      List<Map<String, Object>> axisDefs = (List<Map<String, Object>>) m.get("axes");
      assertEquals(4, axisDefs.size()); // time, channel, y, x
      assertEquals("time", axisDefs.get(0).get("name"));
      assertEquals("time", axisDefs.get(0).get("type"));
      assertEquals("y", axisDefs.get(2).get("name"));
      assertEquals("space", axisDefs.get(2).get("type"));

      List<Map<String, Object>> datasets = (List<Map<String, Object>>) m.get("datasets");
      assertEquals(3, datasets.size());
      for (int level = 0; level < 3; level++) {
         Map<String, Object> ds = datasets.get(level);
         assertEquals(String.valueOf(level), ds.get("path"));
         List<Map<String, Object>> cts =
               (List<Map<String, Object>>) ds.get("coordinateTransformations");
         List<Double> scale = (List<Double>) cts.get(0).get("scale");
         double factor = Math.pow(2, level);
         assertEquals(2.0, scale.get(0), 1e-9);          // time scale, level-independent
         assertEquals(0.1 * factor, scale.get(2), 1e-9); // y scale doubles per level
         assertEquals(0.1 * factor, scale.get(3), 1e-9); // x scale doubles per level
      }
   }

   @SuppressWarnings("unchecked")
   @Test
   void buildsOmeroFromChannels() {
      AxisInfo channelAxis = AxisInfo.builder("channel").type(DimensionType.CHANNEL)
            .channels(Arrays.asList(
                  Channel.builder("DAPI").color("#0000FF").build(),
                  Channel.builder("GFP").color("#00FF00").build()))
            .build();
      Map<String, Object> attrs = NgffMetadataBuilder.buildImageAttributes(
            Collections.singletonList(channelAxis), 1.0, 1.0, "micrometer", 1, PixelType.GRAY16);

      Map<String, Object> omero =
            (Map<String, Object>) NgffMetadataBuilder.omeMetadata(attrs).get("omero");
      List<Map<String, Object>> channels = (List<Map<String, Object>>) omero.get("channels");
      assertEquals(2, channels.size());
      assertEquals("DAPI", channels.get(0).get("label"));
      assertEquals("0000FF", channels.get(0).get("color"));
      assertEquals("GFP", channels.get(1).get("label"));
   }

   @Test
   void omittedWhenNoChannels() {
      Map<String, Object> attrs = NgffMetadataBuilder.buildImageAttributes(
            Collections.singletonList(AxisInfo.builder("time").type(DimensionType.TIME).build()),
            1.0, 1.0, "micrometer", 1, PixelType.GRAY16);
      assertNull(NgffMetadataBuilder.omeMetadata(attrs).get("omero"));
      assertTrue(NgffMetadataBuilder.omeMetadata(attrs).containsKey("multiscales"));
   }
}
