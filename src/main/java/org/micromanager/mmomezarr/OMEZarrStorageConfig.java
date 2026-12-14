package org.micromanager.mmomezarr;

import org.micromanager.mmomezarr.backend.ArrayBackend;
import org.micromanager.mmomezarr.backend.ZarrJavaBackend;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;

/**
 * Configuration for a new {@link OMEZarrStorage} dataset.
 *
 * <p>All fields have sensible defaults; the common case is
 * {@code new OMEZarrStorageConfig()} plus perhaps a channel/pixel-size description for richer
 * OME metadata. Non-position axes may be declared up front (bounded, best performance) or
 * discovered dynamically from the first {@code putImage} call.
 */
public final class OMEZarrStorageConfig {

   /**
    * Ordered non-position axes (excluding the trailing spatial y/x, which are implicit).
    * If empty, the axis set and order are inferred from the first image's axes map, using
    * the OME-NGFF canonical order (time, channel, z, then any custom axes alphabetically).
    */
   private List<AxisInfo> axes = new ArrayList<>();

   /** Name of the axis that maps to separate OME-Zarr image groups. */
   private String positionAxis = "position";

   /** Physical pixel size for the y and x axes (in {@link #spatialUnit}). */
   private double pixelSizeY = 1.0;
   private double pixelSizeX = 1.0;
   private String spatialUnit = "micrometer";

   private Compression compression = Compression.ZSTD;

   /** Chunk extent in x and y; 0 means "use the full plane extent". */
   private int chunkX = 0;
   private int chunkY = 0;

   /** Opt-in Zarr v3 sharding (see README for the streaming trade-off). */
   private boolean sharding = false;
   private int shardSizeChunks = 1;

   /** Number of pyramid resolution levels (1 = no pyramid). Each level halves y and x. */
   private int numResolutionLevels = 1;

   /** If true, {@code putImage} auto-computes and writes all pyramid levels by 2x2 averaging. */
   private boolean autoDownsample = true;

   /** Bounded size of the writer queue; a full queue applies back-pressure to producers. */
   private int savingQueueSize = 50;

   /**
    * Factory for the storage engine, given the dataset root. Defaults to the pure-Java
    * zarr-java backend; swap in an alternative {@link ArrayBackend} (e.g. a native/tensorstore
    * engine) without touching the storage logic.
    */
   private Function<Path, ArrayBackend> backendFactory = ZarrJavaBackend::new;

   public List<AxisInfo> getAxes() {
      return axes;
   }

   public OMEZarrStorageConfig axes(List<AxisInfo> axes) {
      this.axes = new ArrayList<>(axes);
      return this;
   }

   public OMEZarrStorageConfig addAxis(AxisInfo axis) {
      this.axes.add(axis);
      return this;
   }

   public String getPositionAxis() {
      return positionAxis;
   }

   public OMEZarrStorageConfig positionAxis(String positionAxis) {
      this.positionAxis = positionAxis;
      return this;
   }

   public double getPixelSizeY() {
      return pixelSizeY;
   }

   public double getPixelSizeX() {
      return pixelSizeX;
   }

   public OMEZarrStorageConfig pixelSize(double sizeYAndX) {
      this.pixelSizeY = sizeYAndX;
      this.pixelSizeX = sizeYAndX;
      return this;
   }

   public OMEZarrStorageConfig pixelSize(double sizeY, double sizeX) {
      this.pixelSizeY = sizeY;
      this.pixelSizeX = sizeX;
      return this;
   }

   public String getSpatialUnit() {
      return spatialUnit;
   }

   public OMEZarrStorageConfig spatialUnit(String spatialUnit) {
      this.spatialUnit = spatialUnit;
      return this;
   }

   public Compression getCompression() {
      return compression;
   }

   public OMEZarrStorageConfig compression(Compression compression) {
      this.compression = compression;
      return this;
   }

   public int getChunkX() {
      return chunkX;
   }

   public int getChunkY() {
      return chunkY;
   }

   public OMEZarrStorageConfig chunkXY(int chunkY, int chunkX) {
      this.chunkY = chunkY;
      this.chunkX = chunkX;
      return this;
   }

   public boolean isSharding() {
      return sharding;
   }

   public int getShardSizeChunks() {
      return shardSizeChunks;
   }

   /**
    * Zarr v3 sharding: store several chunks in one file.
    *
    * @param sharding        whether to shard
    * @param shardSizeChunks number of chunks along y and along x that a shard holds (so a
    *                        shard holds up to shardSizeChunks squared chunks of one plane).
    *                        Where the plane has fewer whole chunks than this along a
    *                        dimension, the shard holds as many as fit. At least 1.
    */
   public OMEZarrStorageConfig sharding(boolean sharding, int shardSizeChunks) {
      if (shardSizeChunks < 1) {
         throw new IllegalArgumentException("shardSizeChunks must be at least 1");
      }
      this.sharding = sharding;
      this.shardSizeChunks = shardSizeChunks;
      return this;
   }

   public int getNumResolutionLevels() {
      return numResolutionLevels;
   }

   public OMEZarrStorageConfig numResolutionLevels(int levels) {
      if (levels < 1) {
         throw new IllegalArgumentException("numResolutionLevels must be >= 1");
      }
      this.numResolutionLevels = levels;
      return this;
   }

   public boolean isAutoDownsample() {
      return autoDownsample;
   }

   public OMEZarrStorageConfig autoDownsample(boolean autoDownsample) {
      this.autoDownsample = autoDownsample;
      return this;
   }

   public int getSavingQueueSize() {
      return savingQueueSize;
   }

   public OMEZarrStorageConfig savingQueueSize(int savingQueueSize) {
      this.savingQueueSize = savingQueueSize;
      return this;
   }

   public Function<Path, ArrayBackend> getBackendFactory() {
      return backendFactory;
   }

   public OMEZarrStorageConfig backendFactory(Function<Path, ArrayBackend> backendFactory) {
      if (backendFactory == null) {
         throw new IllegalArgumentException("backendFactory must not be null");
      }
      this.backendFactory = backendFactory;
      return this;
   }
}
