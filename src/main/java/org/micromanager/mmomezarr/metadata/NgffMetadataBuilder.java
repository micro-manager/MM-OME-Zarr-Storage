package org.micromanager.mmomezarr.metadata;

import org.micromanager.mmomezarr.AxisInfo;
import org.micromanager.mmomezarr.Channel;
import org.micromanager.mmomezarr.PixelType;
import org.micromanager.mmomezarr.Version;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Builds OME-NGFF v0.5 attribute maps for OME-Zarr image and container groups.
 *
 * <p>Adapted from the sibling {@code ome-writersJ} project and extended to emit one
 * {@code multiscales.datasets} entry per pyramid level, each with a correctly scaled
 * coordinate transformation (spatial scale = base pixel size × 2^level).
 */
public final class NgffMetadataBuilder {

   private NgffMetadataBuilder() { }

   /** Key under which OME-NGFF 0.5 keeps all of its metadata in a group's attributes. */
   public static final String OME_KEY = "ome";

   /**
    * Full attributes map for an OME-Zarr image group: the OME-NGFF metadata, under the
    * {@code ome} key as OME-NGFF 0.5 requires.
    *
    * @param nonSpatialAxes ordered non-spatial, non-position axes (time/channel/z/custom)
    * @param pixelSizeY     physical pixel size along y at level 0
    * @param pixelSizeX     physical pixel size along x at level 0
    * @param spatialUnit    unit for y/x (e.g. {@code "micrometer"})
    * @param numLevels      number of pyramid levels (>= 1)
    * @param pixelType      pixel type (used to set omero window ranges)
    */
   public static Map<String, Object> buildImageAttributes(
         List<AxisInfo> nonSpatialAxes, double pixelSizeY, double pixelSizeX,
         String spatialUnit, int numLevels, PixelType pixelType) {

      Map<String, Object> ome = newOmeBlock();
      ome.put("multiscales", buildMultiscales(
            nonSpatialAxes, pixelSizeY, pixelSizeX, spatialUnit, numLevels));
      Map<String, Object> omero = buildOmero(nonSpatialAxes, pixelType);
      if (omero != null) {
         ome.put("omero", omero);
      }
      return wrap(ome);
   }

   /** Attributes for a bioformats2raw-layout container (multi-position) root group. */
   public static Map<String, Object> buildBf2RawRootAttributes() {
      Map<String, Object> ome = newOmeBlock();
      ome.put("bioformats2raw.layout", 3);
      return wrap(ome);
   }

   /**
    * Attributes for the {@code OME} group of a bioformats2raw-layout container, which lists
    * the image groups so that readers can find them without scanning the directory.
    *
    * @param series paths of the image groups, relative to the root, in order
    */
   public static Map<String, Object> buildSeriesAttributes(List<String> series) {
      Map<String, Object> ome = newOmeBlock();
      ome.put("series", new ArrayList<>(series));
      return wrap(ome);
   }

   /**
    * The OME-NGFF metadata held in a group's attributes: what is under the {@code ome} key,
    * or the attributes themselves for datasets written before the metadata moved there
    * (format 1.0 of this library).
    */
   public static Map<String, Object> omeMetadata(Map<String, Object> attributes) {
      Object ome = attributes.get(OME_KEY);
      if (ome instanceof Map) {
         @SuppressWarnings("unchecked")
         Map<String, Object> m = (Map<String, Object>) ome;
         return m;
      }
      return attributes;
   }

   private static Map<String, Object> newOmeBlock() {
      Map<String, Object> ome = new LinkedHashMap<>();
      ome.put("version", Version.NGFF_VERSION);
      return ome;
   }

   private static Map<String, Object> wrap(Map<String, Object> ome) {
      Map<String, Object> attrs = new LinkedHashMap<>();
      attrs.put(OME_KEY, ome);
      return attrs;
   }

   // -------------------------------------------------------------------------

   private static List<Map<String, Object>> buildMultiscales(
         List<AxisInfo> nonSpatialAxes, double pixelSizeY, double pixelSizeX,
         String spatialUnit, int numLevels) {
      Map<String, Object> ms = new LinkedHashMap<>();
      ms.put("axes", buildAxes(nonSpatialAxes, spatialUnit));
      ms.put("datasets", buildDatasets(nonSpatialAxes, pixelSizeY, pixelSizeX, numLevels));
      return Collections.singletonList(ms);
   }

   private static List<Map<String, Object>> buildAxes(
         List<AxisInfo> nonSpatialAxes, String spatialUnit) {
      List<Map<String, Object>> axes = new ArrayList<>();
      for (AxisInfo a : nonSpatialAxes) {
         Map<String, Object> axis = new LinkedHashMap<>();
         axis.put("name", a.getName());
         String type = a.getType() == null ? null : a.getType().ngffType();
         if (type != null) {
            axis.put("type", type);
         }
         if (a.getUnit() != null) {
            axis.put("unit", a.getUnit());
         }
         axes.add(axis);
      }
      axes.add(spatialAxis("y", spatialUnit));
      axes.add(spatialAxis("x", spatialUnit));
      return axes;
   }

   private static Map<String, Object> spatialAxis(String name, String unit) {
      Map<String, Object> axis = new LinkedHashMap<>();
      axis.put("name", name);
      axis.put("type", "space");
      if (unit != null) {
         axis.put("unit", unit);
      }
      return axis;
   }

   private static List<Map<String, Object>> buildDatasets(
         List<AxisInfo> nonSpatialAxes, double pixelSizeY, double pixelSizeX, int numLevels) {
      List<Map<String, Object>> datasets = new ArrayList<>();
      for (int level = 0; level < numLevels; level++) {
         Map<String, Object> dataset = new LinkedHashMap<>();
         dataset.put("path", String.valueOf(level));
         dataset.put("coordinateTransformations",
               buildScaleTransform(nonSpatialAxes, pixelSizeY, pixelSizeX, level));
         datasets.add(dataset);
      }
      return datasets;
   }

   private static List<Map<String, Object>> buildScaleTransform(
         List<AxisInfo> nonSpatialAxes, double pixelSizeY, double pixelSizeX, int level) {
      double factor = Math.pow(2, level);
      List<Double> scales = new ArrayList<>();
      for (AxisInfo a : nonSpatialAxes) {
         scales.add(a.getScale());
      }
      scales.add(pixelSizeY * factor);
      scales.add(pixelSizeX * factor);
      Map<String, Object> xform = new LinkedHashMap<>();
      xform.put("type", "scale");
      xform.put("scale", scales);
      return Collections.singletonList(xform);
   }

   private static Map<String, Object> buildOmero(List<AxisInfo> nonSpatialAxes, PixelType pt) {
      AxisInfo channelAxis = null;
      for (AxisInfo a : nonSpatialAxes) {
         if (a.isChannel()) {
            channelAxis = a;
            break;
         }
      }
      if (channelAxis == null || channelAxis.getChannels() == null
            || channelAxis.getChannels().isEmpty()) {
         return null;
      }
      double[] range = windowRange(pt);
      List<Map<String, Object>> channels = new ArrayList<>();
      for (Channel ch : channelAxis.getChannels()) {
         Map<String, Object> chanMap = new LinkedHashMap<>();
         chanMap.put("label", ch.getName());
         String hex = ch.getColor() != null
               ? ch.getColor().replaceAll("^#", "").toUpperCase() : "FFFFFF";
         chanMap.put("color", hex);
         Map<String, Object> window = new LinkedHashMap<>();
         window.put("min", range[0]);
         window.put("max", range[1]);
         window.put("start", range[0]);
         window.put("end", range[1]);
         chanMap.put("window", window);
         chanMap.put("active", true);
         channels.add(chanMap);
      }
      Map<String, Object> omero = new LinkedHashMap<>();
      omero.put("channels", channels);
      return omero;
   }

   private static double[] windowRange(PixelType pt) {
      switch (pt) {
         case GRAY8:  return new double[]{0, 255};
         case GRAY16: return new double[]{0, 65535};
         case GRAY32: return new double[]{0, 1};
         default:     return new double[]{0, 65535};
      }
   }
}
