package org.micromanager.mmomezarr;

import org.micromanager.mmomezarr.backend.ArrayBackend;
import org.micromanager.mmomezarr.metadata.NgffMetadataBuilder;
import org.micromanager.mmomezarr.metadata.PerImageMetadataStore;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.LinkedBlockingQueue;

/**
 * Disk-backed, streaming OME-Zarr (OME-NGFF v0.5 / Zarr v3) storage with a multiscale pyramid
 * and concurrent read-while-write. Modeled on {@code org.micromanager.ndtiffstorage.NDTiffStorage}:
 * a single writer thread drains a bounded queue (back-pressure), images are readable from an
 * in-memory write-pending buffer the instant they are queued, and pyramid levels can be added
 * at any time.
 *
 * <p>Axis layout is either declared via {@link OMEZarrStorageConfig} or inferred from the first
 * image. The position axis (default {@code "position"}) maps to separate OME-Zarr image groups
 * (bioformats2raw layout); the remaining axes plus the implicit spatial y/x form each array.
 */
public final class OMEZarrStorage implements MultiresOMEZarrAPI {

   private static final String MM_NS = "micro-manager";
   /** Group of a multi-position (bioformats2raw layout) dataset that lists its positions. */
   private static final String SERIES_GROUP = "OME";

   private final Path root;
   private final String name;
   private final String uniqueAcqName;
   private final String summaryMetadataJson;
   private final OMEZarrStorageConfig config;
   private final ArrayBackend backend;
   private final PerImageMetadataStore perImageMeta;

   // Writer thread + bounded queue (NDTiff-style back-pressure).
   private final ExecutorService writeExecutor;
   // Prepares an image's pyramid levels (downsampling and the backend's own encode+write) on
   // several threads; the single writer thread then only awaits the result and does the
   // lightweight bookkeeping (metadata append, index updates) in queued order. Bypassed for a
   // sharded dataset, where several chunks can land in the same shard file (see writeAllLevels).
   private final ExecutorService encodeExecutor;
   private final LinkedBlockingQueue<FutureTask<Void>> writingQueue;
   private final int writingQueueMaxSize;
   private volatile Exception writingException;

   // Read-during-write buffers and indices.
   private final Map<String, PendingImage> pending = new ConcurrentHashMap<>();
   private final Map<Integer, Set<String>> keysByLevel = new ConcurrentHashMap<>();
   private final Map<String, String> customMetadata = new ConcurrentHashMap<>();
   private final Set<Integer> initializedPositions = ConcurrentHashMap.newKeySet();

   // Lazily resolved layout (set on first image / on load).
   private volatile boolean layoutResolved;
   private volatile PixelType pixelType;
   private volatile int fullWidth;
   private volatile int fullHeight;
   private volatile List<AxisInfo> nonSpatialAxes; // ordered array axes (excl. y/x, position)
   private volatile boolean multiPosition;
   private volatile int numResLevels;

   private volatile boolean finished;
   private final boolean readOnly;

   private static final class PendingImage {
      final Object pix;
      final EssentialImageMetadata essential;
      PendingImage(Object pix, EssentialImageMetadata essential) {
         this.pix = pix;
         this.essential = essential;
      }
   }

   // -------------------------------------------------------------------------
   // Construction
   // -------------------------------------------------------------------------

   /**
    * Create a new dataset for writing.
    *
    * @param dir                 parent directory
    * @param name                dataset name (a {@code .ome.zarr} folder is created under dir)
    * @param summaryMetadataJson opaque summary metadata JSON (may be null)
    * @param config              storage configuration (may be null for defaults)
    */
   public OMEZarrStorage(String dir, String name, String summaryMetadataJson,
                         OMEZarrStorageConfig config) {
      this.readOnly = false;
      this.name = name;
      this.config = config == null ? new OMEZarrStorageConfig() : config;
      this.summaryMetadataJson = summaryMetadataJson;
      this.numResLevels = this.config.getNumResolutionLevels();

      String folder = name.endsWith(".ome.zarr") ? name : name + ".ome.zarr";
      Path candidate = Paths.get(dir, folder);
      candidate = uniquify(candidate);
      this.root = candidate;
      this.uniqueAcqName = root.getFileName().toString();
      try {
         Files.createDirectories(root);
      } catch (IOException e) {
         throw new UncheckedIOException(e);
      }

      this.backend = this.config.getBackendFactory().apply(root);
      this.perImageMeta = PerImageMetadataStore.createWritable(root);

      this.writingQueueMaxSize = this.config.getSavingQueueSize();
      this.writingQueue = new LinkedBlockingQueue<>(writingQueueMaxSize);
      this.writeExecutor = Executors.newSingleThreadExecutor(r -> {
         Thread t = new Thread(r, "OMEZarr writing executor");
         t.setDaemon(true);
         return t;
      });
      this.encodeExecutor = newEncodeExecutor();
   }

   /** Open an existing dataset for reading. */
   public static OMEZarrStorage load(String dir) {
      return load(dir, null);
   }

   /** Open an existing dataset for reading with a custom config (e.g. a different backend). */
   public static OMEZarrStorage load(String dir, OMEZarrStorageConfig config) {
      return new OMEZarrStorage(Paths.get(dir),
            config == null ? new OMEZarrStorageConfig() : config);
   }

   private OMEZarrStorage(Path root, OMEZarrStorageConfig config) {
      this.readOnly = true;
      this.finished = true;
      this.root = root;
      this.name = root.getFileName().toString();
      this.uniqueAcqName = this.name;
      this.config = config;
      this.backend = config.getBackendFactory().apply(root);
      this.perImageMeta = PerImageMetadataStore.openReadOnly(root);
      // A reopened dataset is read-only for its source images, but lower-resolution pyramid
      // levels may still be added on demand (e.g. when a viewer zooms out on a large mosaic),
      // so it needs a live writer queue just like a fresh dataset.
      this.writingQueueMaxSize = this.config.getSavingQueueSize();
      this.writingQueue = new LinkedBlockingQueue<>(writingQueueMaxSize);
      this.writeExecutor = Executors.newSingleThreadExecutor(r -> {
         Thread t = new Thread(r, "OMEZarr writing executor");
         t.setDaemon(true);
         return t;
      });
      this.encodeExecutor = newEncodeExecutor();
      String summary = null;
      try {
         Map<String, Object> rootAttrs = backend.readGroupJson("");
         multiPosition = NgffMetadataBuilder.omeMetadata(rootAttrs)
               .containsKey("bioformats2raw.layout");
         Object mm = rootAttrs.get(MM_NS);
         if (mm instanceof Map) {
            @SuppressWarnings("unchecked")
            Map<String, Object> mmMap = (Map<String, Object>) mm;
            Object s = mmMap.get("summary");
            if (s != null) {
               summary = JsonUtil.toJson(s);
            }
            Object custom = mmMap.get("custom");
            if (custom instanceof Map) {
               for (Map.Entry<?, ?> e : ((Map<?, ?>) custom).entrySet()) {
                  customMetadata.put(String.valueOf(e.getKey()), JsonUtil.toJson(e.getValue()));
               }
            }
         }
         loadLayoutFromDisk();
      } catch (Exception e) {
         throw new RuntimeException("Failed to load dataset at " + root, e);
      }
      this.summaryMetadataJson = summary;
   }

   // -------------------------------------------------------------------------
   // Write path
   // -------------------------------------------------------------------------

   @Override
   public Future<Void> putImage(Object pixels, String metadataJson, Map<String, Object> axes,
                                boolean rgb, int bitDepth, int imageHeight, int imageWidth) {
      return putImageInternal(pixels, metadataJson, axes, rgb, bitDepth, imageHeight, imageWidth,
            -1 /* all levels per config */);
   }

   @Override
   public Future<Void> putImage(Object pixels, String metadataJson, Map<String, Object> axes,
                                boolean rgb, int bitDepth, int imageHeight, int imageWidth,
                                int resolutionLevel) {
      return putImageInternal(pixels, metadataJson, axes, rgb, bitDepth, imageHeight, imageWidth,
            resolutionLevel);
   }

   private Future<Void> putImageInternal(Object pixels, String metadataJson,
                                         Map<String, Object> axes, boolean rgb, int bitDepth,
                                         int imageHeight, int imageWidth, int explicitLevel) {
      if (readOnly || finished) {
         throw new IllegalStateException("Dataset is not writable.");
      }
      rethrowIfWriteFailed();
      if (!layoutResolved) {
         synchronized (this) {
            if (!layoutResolved) {
               resolveLayout(axes, rgb, bitDepth, imageWidth, imageHeight);
            }
         }
      }
      final PixelType pt = pixelType;
      final Map<String, Object> axesCopy = new LinkedHashMap<>(axes);
      final String axesKey = AxesKey.serialize(axesCopy);
      final int posIndex = multiPosition ? AxesKey.intValue(axesCopy, config.getPositionAxis(), 0) : 0;

      // Record per-image metadata in memory synchronously (readable immediately); the flushed
      // sidecar append happens on the writer thread.
      perImageMeta.put(axesKey, metadataJson);

      // Levels this write will produce. Downsampling and the backend's encode+write run on the
      // encode pool (parallel across images, not across levels of the same image, since each
      // level's pixels depend on the previous one); until they are written, reads of the higher
      // levels are synthesized on demand from the pending base image. Sharded datasets keep this
      // on the writer thread instead: several chunks can land in the same shard file, and that
      // read-modify-write has not been validated for concurrent callers (see
      // ConcurrentWriteBlockStressTest, which only covers the unsharded, one-file-per-chunk case).
      final int firstLevel = explicitLevel >= 0 ? explicitLevel : 0;
      final int lastLevel = explicitLevel >= 0 ? explicitLevel
            : (config.isAutoDownsample() ? numResLevels - 1 : 0);

      EssentialImageMetadata em = new EssentialImageMetadata(
            levelWidth(firstLevel), levelHeight(firstLevel), pt.bitDepth(), false);
      pending.put(pendingKey(firstLevel, axesKey), new PendingImage(pixels, em));
      for (int level = firstLevel; level <= lastLevel; level++) {
         keysByLevel.computeIfAbsent(level, k -> ConcurrentHashMap.newKeySet()).add(axesKey);
      }

      final Future<Void> written = config.isSharding() ? null : encodeExecutor.submit(
            () -> writeAllLevels(posIndex, pixels, pt, firstLevel, lastLevel, axesCopy));

      return submitWrite(() -> {
         if (written != null) {
            await(written);
         } else {
            writeAllLevels(posIndex, pixels, pt, firstLevel, lastLevel, axesCopy);
         }
         perImageMeta.append(axesCopy, metadataJson);
         pending.remove(pendingKey(firstLevel, axesKey));
         return null;
      });
   }

   /** Downsamples and writes every pyramid level of one image, from {@code firstLevel} on. */
   private Void writeAllLevels(int posIndex, Object pixels, PixelType pt, int firstLevel,
                               int lastLevel, Map<String, Object> axesCopy) throws Exception {
      ensurePositionInitialized(posIndex);
      Object cur = pixels;
      int w = levelWidth(firstLevel);
      int h = levelHeight(firstLevel);
      writeLevel(posIndex, firstLevel, axesCopy, cur);
      for (int level = firstLevel + 1; level <= lastLevel; level++) {
         cur = Downsampler.downsample(cur, w, h, pt);
         w = Downsampler.downWidth(w);
         h = Downsampler.downHeight(h);
         writeLevel(posIndex, level, axesCopy, cur);
      }
      return null;
   }

   private void writeLevel(int posIndex, int level, Map<String, Object> axes, Object pix)
         throws Exception {
      ensureLevelArray(posIndex, level);
      String arrayId = arrayId(posIndex, level);
      int rank = nonSpatialAxes.size() + 2;
      long[] offset = new long[rank];
      long[] minShape = new long[rank];
      for (int i = 0; i < nonSpatialAxes.size(); i++) {
         int idx = AxesKey.intValue(axes, nonSpatialAxes.get(i).getName(), 0);
         offset[i] = idx;
         minShape[i] = idx + 1;
      }
      int lh = levelHeight(level);
      int lw = levelWidth(level);
      offset[rank - 2] = 0;
      offset[rank - 1] = 0;
      minShape[rank - 2] = lh;
      minShape[rank - 1] = lw;
      backend.ensureShape(arrayId, minShape);

      int[] blockShape = new int[rank];
      Arrays.fill(blockShape, 1);
      blockShape[rank - 2] = lh;
      blockShape[rank - 1] = lw;
      backend.writeBlock(arrayId, offset, blockShape, pix);
   }

   // -------------------------------------------------------------------------
   // Pyramid
   // -------------------------------------------------------------------------

   @Override
   public int getNumResLevels() {
      return numResLevels;
   }

   @Override
   public synchronized void setMaxResolutionLevel(int newNumLevels) {
      // Adding pyramid levels only writes derived (downsampled) data, so it is permitted even on a
      // reopened, otherwise read-only dataset (new source images are still rejected by putImage).
      // Requires a resolved layout to know the axes/pixel type to downsample.
      if (!layoutResolved) {
         return;
      }
      if (newNumLevels <= numResLevels) {
         return;
      }
      final int oldLevels = numResLevels;
      final int target = newNumLevels;
      Future<Void> f = submitWrite(() -> {
         for (int level = oldLevels; level < target; level++) {
            backfillLevel(level, target);
         }
         numResLevels = target;
         rewriteAllImageGroupMetadata();
         return null;
      });
      awaitWrite(f);
   }

   /**
    * Back-fills one pyramid level by downsampling every known image at the level below it,
    * across every position. A level is always fully written before the next one starts, since
    * that one reads it. Within a level, each image's read + downsample + write is independent
    * (a distinct source plane, a distinct destination chunk), so they run on the encode pool —
    * the same one {@link #putImageInternal} uses — except for a sharded dataset, where several
    * chunks can land in the same shard file (see {@link #writeAllLevels}).
    */
   private void backfillLevel(int level, int target) throws Exception {
      List<Callable<Void>> tasks = new ArrayList<>();
      for (Integer posIndex : new ArrayList<>(initializedPositions)) {
         ensureLevelArrayAt(posIndex, level, target);
         levelShape(posIndex, level - 1); // open the source array on this thread first
         Set<String> keys = keysByLevel.getOrDefault(level - 1, java.util.Collections.emptySet());
         for (String key : new ArrayList<>(keys)) {
            Map<String, Object> axes = AxesKey.deserialize(key);
            if (multiPosition
                  && AxesKey.intValue(axes, config.getPositionAxis(), 0) != posIndex) {
               continue;
            }
            final int pos = posIndex;
            tasks.add(() -> {
               Object prev = readPlane(pos, level - 1, axes);
               if (prev == null) {
                  return null;
               }
               Object down = Downsampler.downsample(prev, levelWidth(level - 1),
                     levelHeight(level - 1), pixelType);
               writeLevel(pos, level, axes, down);
               keysByLevel.computeIfAbsent(level, k -> ConcurrentHashMap.newKeySet()).add(key);
               return null;
            });
         }
      }
      if (config.isSharding()) {
         for (Callable<Void> task : tasks) {
            task.call();
         }
         return;
      }
      List<Future<Void>> futures = new ArrayList<>(tasks.size());
      for (Callable<Void> task : tasks) {
         futures.add(encodeExecutor.submit(task));
      }
      for (Future<Void> future : futures) {
         await(future);
      }
   }

   // -------------------------------------------------------------------------
   // Read path
   // -------------------------------------------------------------------------

   @Override
   public OMEZarrImage getImage(Map<String, Object> axes) {
      return getImage(axes, 0);
   }

   @Override
   public OMEZarrImage getImage(Map<String, Object> axes, int level) {
      String axesKey = AxesKey.serialize(axes);
      PendingImage p = pending.get(pendingKey(level, axesKey));
      if (p != null) {
         return new OMEZarrImage(p.pix, perImageMeta.get(axesKey));
      }
      Object pix = pendingDownsampled(axesKey, level);
      if (pix == null) {
         pix = readPlane(posIndexOf(axes), level, axes);
      }
      if (pix == null) {
         return null;
      }
      return new OMEZarrImage(pix, perImageMeta.get(axesKey));
   }

   /**
    * While a base image is still queued, its auto-downsampled pyramid levels do not exist yet
    * (they are computed on the writer thread); synthesize them on demand so every registered
    * level stays readable the instant the image is queued. Returns null when not applicable.
    */
   private Object pendingDownsampled(String axesKey, int level) {
      if (level <= 0) {
         return null;
      }
      Set<String> keys = keysByLevel.get(level);
      if (keys == null || !keys.contains(axesKey)) {
         return null;
      }
      PendingImage base = pending.get(pendingKey(0, axesKey));
      if (base == null) {
         return null;
      }
      Object pix = base.pix;
      int w = base.essential.getWidth();
      int h = base.essential.getHeight();
      for (int l = 0; l < level; l++) {
         pix = Downsampler.downsample(pix, w, h, pixelType);
         w = Downsampler.downWidth(w);
         h = Downsampler.downHeight(h);
      }
      return pix;
   }

   @Override
   public String getImageMetadata(Map<String, Object> axes) {
      return perImageMeta.get(AxesKey.serialize(axes));
   }

   @Override
   public EssentialImageMetadata getEssentialImageMetadata(Map<String, Object> axes) {
      return getEssentialImageMetadata(axes, 0);
   }

   @Override
   public EssentialImageMetadata getEssentialImageMetadata(Map<String, Object> axes, int level) {
      String axesKey = AxesKey.serialize(axes);
      PendingImage p = pending.get(pendingKey(level, axesKey));
      if (p != null) {
         return p.essential;
      }
      if (!hasImage(axes, level)) {
         return null;
      }
      // Report the level array's true spatial extent (matches what readPlane returns).
      long[] shape = levelShape(posIndexOf(axes), level);
      int w = shape != null ? (int) shape[shape.length - 1] : levelWidth(level);
      int h = shape != null ? (int) shape[shape.length - 2] : levelHeight(level);
      return new EssentialImageMetadata(w, h, pixelType.bitDepth(), false);
   }

   @Override
   public boolean hasImage(Map<String, Object> axes) {
      return hasImage(axes, 0);
   }

   @Override
   public boolean hasImage(Map<String, Object> axes, int level) {
      String axesKey = AxesKey.serialize(axes);
      if (pending.containsKey(pendingKey(level, axesKey))) {
         return true;
      }
      Set<String> keys = keysByLevel.get(level);
      return keys != null && keys.contains(axesKey);
   }

   @Override
   public Set<Map<String, Object>> getAxesSet() {
      Set<Map<String, Object>> out = new HashSet<>();
      Set<String> keys = keysByLevel.getOrDefault(0, java.util.Collections.emptySet());
      for (String key : keys) {
         out.add(AxesKey.deserialize(key));
      }
      return out;
   }

   private Object readPlane(int posIndex, int level, Map<String, Object> axes) {
      if (!layoutResolved) {
         return null;
      }
      try {
         long[] shape = levelShape(posIndex, level);
         if (shape == null) {
            return null;
         }
         int rank = shape.length;
         long[] offset = new long[rank];
         int[] blockShape = new int[rank];
         Arrays.fill(blockShape, 1);
         for (int i = 0; i < rank - 2; i++) {
            int idx = AxesKey.intValue(axes, nonSpatialAxes.get(i).getName(), 0);
            // Dense array indices must be non-negative and within the current extent; a
            // negative index (e.g. a signed tile coordinate not mapped by the caller) has no
            // stored plane, so degrade gracefully rather than reading out of the array.
            if (idx < 0 || idx >= shape[i]) {
               return null;
            }
            offset[i] = idx;
         }
         // Read the level array's actual spatial extent rather than recomputing it, so odd
         // sizes, tile overlap, or resize timing can never push the request out of domain.
         blockShape[rank - 2] = (int) shape[rank - 2];
         blockShape[rank - 1] = (int) shape[rank - 1];
         return backend.readBlock(arrayId(posIndex, level), offset, blockShape);
      } catch (Exception e) {
         throw new RuntimeException("Read failed at level " + level, e);
      }
   }

   /** Actual shape of a (position, level) array, opening it from disk if needed; null if absent. */
   private long[] levelShape(int posIndex, int level) {
      String arrayId = arrayId(posIndex, level);
      if (!backend.hasArray(arrayId)) {
         String relPath = relPath(posIndex, level);
         if (!Files.exists(root.resolve(relPath).resolve("zarr.json"))) {
            return null;
         }
         try {
            backend.openArray(arrayId, relPath);
         } catch (Exception e) {
            return null;
         }
      }
      return backend.getShape(arrayId);
   }

   // -------------------------------------------------------------------------
   // Metadata accessors
   // -------------------------------------------------------------------------

   @Override
   public String getSummaryMetadata() {
      return summaryMetadataJson;
   }

   @Override
   public synchronized void setCustomMetadata(String key, String json) {
      customMetadata.put(key, json);
      if (!readOnly && layoutResolved) {
         try {
            writeRootGroup();
         } catch (Exception e) {
            throw new RuntimeException(e);
         }
      }
   }

   @Override
   public String getCustomMetadata(String key) {
      return customMetadata.get(key);
   }

   // -------------------------------------------------------------------------
   // Lifecycle
   // -------------------------------------------------------------------------

   @Override
   public boolean isFinished() {
      return finished;
   }

   @Override
   public void checkForWritingException() throws Exception {
      if (writingException != null) {
         throw writingException;
      }
   }

   @Override
   public void finishedWriting() {
      if (readOnly || finished) {
         return;
      }
      // Drain the queue by submitting a no-op and waiting.
      Future<Void> f = submitWrite(() -> null);
      awaitWrite(f);
      try {
         backend.flush();
      } catch (Exception e) {
         throw new RuntimeException(e);
      }
      finished = true;
   }

   @Override
   public String getDiskLocation() {
      return root.toString();
   }

   @Override
   public String getUniqueAcqName() {
      return uniqueAcqName;
   }

   @Override
   public int getWritingQueueTaskSize() {
      return writingQueue == null ? 0 : writingQueue.size();
   }

   @Override
   public int getWritingQueueTaskMaxSize() {
      return writingQueueMaxSize;
   }

   @Override
   public void close() {
      try {
         closeAndWait();
      } catch (InterruptedException e) {
         Thread.currentThread().interrupt();
      }
   }

   @Override
   public void closeAndWait() throws InterruptedException {
      if (!readOnly && !finished) {
         finishedWriting();
      }
      if (writeExecutor != null) {
         writeExecutor.shutdown();
      }
      if (encodeExecutor != null) {
         encodeExecutor.shutdown();
      }
      perImageMeta.close();
      backend.close();
   }

   // -------------------------------------------------------------------------
   // Writer queue plumbing (NDTiff-style blocking handoff)
   // -------------------------------------------------------------------------

   /**
    * A failed write as {@link #checkForWritingException} reports it. An {@link Error} (a
    * linkage error from a jar built for another Java version, an out-of-memory error) is a
    * failed write like any other: wrapped, so that it is reported and not lost with the
    * writer thread's task.
    */
   private static Exception asException(Throwable failure) {
      return failure instanceof Exception ? (Exception) failure
            : new RuntimeException("Writing failed: " + failure, failure);
   }

   private Future<Void> submitWrite(java.util.concurrent.Callable<Void> task) {
      FutureTask<Void> ft = new FutureTask<>(() -> {
         try {
            return task.call();
         } catch (Throwable e) { // an Error too: see asException
            writingException = asException(e);
            throw e;
         }
      });
      try {
         writingQueue.put(ft); // blocks when full => back-pressure
      } catch (InterruptedException e) {
         Thread.currentThread().interrupt();
         throw new RuntimeException("Interrupted while queueing write", e);
      }
      // One runner per queued task; enqueue-then-submit so a failed enqueue can never leave a
      // runner blocked forever on an empty queue (and the caller never holds a Future that
      // will never run).
      writeExecutor.submit(() -> {
         try {
            writingQueue.take().run();
         } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
         }
      });
      return ft;
   }

   private void awaitWrite(Future<Void> f) {
      try {
         f.get();
      } catch (InterruptedException e) {
         Thread.currentThread().interrupt();
      } catch (ExecutionException e) {
         throw new RuntimeException(e.getCause());
      }
   }

   private void rethrowIfWriteFailed() {
      if (writingException != null) {
         throw new RuntimeException("A previous write failed", writingException);
      }
   }

   /** The result of work handed to the encode pool, with its failure unwrapped. */
   private static <T> T await(Future<T> prepared) throws Exception {
      try {
         return prepared.get();
      } catch (ExecutionException e) {
         Throwable cause = e.getCause();
         if (cause instanceof Exception) {
            throw (Exception) cause;
         }
         throw e;
      }
   }

   private static ExecutorService newEncodeExecutor() {
      int encoders = Math.max(1, Math.min(8, Runtime.getRuntime().availableProcessors() - 1));
      return Executors.newFixedThreadPool(encoders, r -> {
         Thread t = new Thread(r, "OMEZarr encoder");
         t.setDaemon(true);
         return t;
      });
   }

   // -------------------------------------------------------------------------
   // Layout resolution + array/group creation
   // -------------------------------------------------------------------------

   private void resolveLayout(Map<String, Object> axes, boolean rgb, int bitDepth,
                              int width, int height) {
      this.pixelType = PixelType.of(rgb, bitDepth);
      this.fullWidth = width;
      this.fullHeight = height;
      this.multiPosition = axes.containsKey(config.getPositionAxis());
      this.nonSpatialAxes = resolveAxes(axes);
      try {
         writeRootGroup();
      } catch (Exception e) {
         throw new RuntimeException("Failed to write root group", e);
      }
      this.layoutResolved = true;
   }

   private List<AxisInfo> resolveAxes(Map<String, Object> firstAxes) {
      if (!config.getAxes().isEmpty()) {
         List<AxisInfo> out = new ArrayList<>();
         for (AxisInfo a : config.getAxes()) {
            if (a.getType() != DimensionType.POSITION
                  && !a.getName().equals(config.getPositionAxis())) {
               out.add(a);
            }
         }
         return out;
      }
      // Infer from the first image's axes, in OME-NGFF canonical order.
      List<String> names = new ArrayList<>(firstAxes.keySet());
      names.remove(config.getPositionAxis());
      names.sort(Comparator.comparingInt(OMEZarrStorage::canonicalRank)
            .thenComparing(Comparator.naturalOrder()));
      List<AxisInfo> out = new ArrayList<>();
      for (String n : names) {
         out.add(AxisInfo.builder(n).type(inferType(n)).build());
      }
      return out;
   }

   private static int canonicalRank(String axis) {
      switch (axis.toLowerCase()) {
         case "time": case "t": return 0;
         case "channel": case "c": return 1;
         case "z": return 2;
         default: return 3;
      }
   }

   private static DimensionType inferType(String axis) {
      switch (axis.toLowerCase()) {
         case "time": case "t": return DimensionType.TIME;
         case "channel": case "c": return DimensionType.CHANNEL;
         case "z": return DimensionType.SPACE;
         default: return DimensionType.OTHER;
      }
   }

   private void ensurePositionInitialized(int posIndex) throws Exception {
      if (initializedPositions.contains(posIndex)) {
         return;
      }
      synchronized (initializedPositions) {
         if (initializedPositions.contains(posIndex)) {
            return;
         }
         for (int level = 0; level < numResLevels; level++) {
            ensureLevelArrayAt(posIndex, level, numResLevels);
         }
         if (multiPosition) {
            writeImageGroup(posIndex, numResLevels);
         }
         initializedPositions.add(posIndex);
         if (multiPosition) {
            writeSeriesGroup();
         }
      }
   }

   private void ensureLevelArray(int posIndex, int level) throws Exception {
      ensureLevelArrayAt(posIndex, level, numResLevels);
   }

   private void ensureLevelArrayAt(int posIndex, int level, int totalLevels) throws Exception {
      String arrayId = arrayId(posIndex, level);
      if (backend.hasArray(arrayId)) {
         return;
      }
      int rank = nonSpatialAxes.size() + 2;
      long[] shape = new long[rank];
      int[] chunk = new int[rank];
      for (int i = 0; i < nonSpatialAxes.size(); i++) {
         Integer count = nonSpatialAxes.get(i).getCount();
         shape[i] = count != null ? count : 1L;
         chunk[i] = 1;
      }
      int lh = levelHeight(level);
      int lw = levelWidth(level);
      shape[rank - 2] = lh;
      shape[rank - 1] = lw;
      chunk[rank - 2] = config.getChunkY() > 0 ? Math.min(config.getChunkY(), lh) : lh;
      chunk[rank - 1] = config.getChunkX() > 0 ? Math.min(config.getChunkX(), lw) : lw;
      int[] shard = null;
      if (config.isSharding()) {
         // A shard holds shardSizeChunks x shardSizeChunks chunks of one plane. zarr-java does
         // not accept a shard that is larger than the array, so where the plane is smaller
         // than that, the shard holds as many whole chunks as fit in the plane.
         shard = new int[rank];
         for (int i = 0; i < rank; i++) {
            int chunksPerShard = 1;
            if (i >= rank - 2) {
               int wholeChunksInPlane = (int) (shape[i] / chunk[i]);
               chunksPerShard = Math.max(1,
                     Math.min(config.getShardSizeChunks(), wholeChunksInPlane));
            }
            shard[i] = chunk[i] * chunksPerShard;
         }
      }
      // OME-NGFF 0.5: the dimension names of an array are the names of the axes.
      String[] dimensionNames = new String[rank];
      for (int i = 0; i < nonSpatialAxes.size(); i++) {
         dimensionNames[i] = nonSpatialAxes.get(i).getName();
      }
      dimensionNames[rank - 2] = "y";
      dimensionNames[rank - 1] = "x";
      backend.createArray(arrayId, relPath(posIndex, level), shape, chunk, shard,
            pixelType.zarrDtype(), config.getCompression().getId(), dimensionNames);
   }

   // -------------------------------------------------------------------------
   // Group metadata writing
   // -------------------------------------------------------------------------

   private void writeRootGroup() throws Exception {
      Map<String, Object> attrs = new LinkedHashMap<>();
      if (multiPosition) {
         attrs.putAll(NgffMetadataBuilder.buildBf2RawRootAttributes());
      } else {
         attrs.putAll(NgffMetadataBuilder.buildImageAttributes(nonSpatialAxes,
               config.getPixelSizeY(), config.getPixelSizeX(), config.getSpatialUnit(),
               numResLevels, pixelType));
      }
      attrs.put(MM_NS, buildMmNamespace());
      backend.writeGroupJson("", attrs);
   }

   private void writeImageGroup(int posIndex, int totalLevels) throws Exception {
      Map<String, Object> attrs = NgffMetadataBuilder.buildImageAttributes(nonSpatialAxes,
            config.getPixelSizeY(), config.getPixelSizeX(), config.getSpatialUnit(),
            totalLevels, pixelType);
      backend.writeGroupJson(groupPath(posIndex), attrs);
   }

   /**
    * Lists the positions written so far in the {@code OME} group of a multi-position
    * dataset, where readers of the bioformats2raw layout look for the images.
    */
   private void writeSeriesGroup() throws Exception {
      List<Integer> positions = new ArrayList<>(initializedPositions);
      java.util.Collections.sort(positions);
      List<String> series = new ArrayList<>();
      for (Integer posIndex : positions) {
         series.add(groupPath(posIndex));
      }
      backend.writeGroupJson(SERIES_GROUP, NgffMetadataBuilder.buildSeriesAttributes(series));
   }

   private void rewriteAllImageGroupMetadata() throws Exception {
      if (multiPosition) {
         for (Integer posIndex : new ArrayList<>(initializedPositions)) {
            writeImageGroup(posIndex, numResLevels);
         }
      } else {
         writeRootGroup();
      }
   }

   private Map<String, Object> buildMmNamespace() {
      Map<String, Object> mm = new LinkedHashMap<>();
      if (summaryMetadataJson != null) {
         mm.put("summary", JsonUtil.parseObject(summaryMetadataJson));
      }
      if (!customMetadata.isEmpty()) {
         Map<String, Object> custom = new LinkedHashMap<>();
         for (Map.Entry<String, String> e : customMetadata.entrySet()) {
            custom.put(e.getKey(), JsonUtil.parseObject(e.getValue()));
         }
         mm.put("custom", custom);
      }
      mm.put("formatMajor", Version.MAJOR);
      mm.put("formatMinor", Version.MINOR);
      return mm;
   }

   // -------------------------------------------------------------------------
   // Load path
   // -------------------------------------------------------------------------

   private void loadLayoutFromDisk() throws Exception {
      String imageGroup = multiPosition ? firstPositionGroup() : "";
      if (imageGroup == null) {
         return; // empty dataset
      }
      Map<String, Object> attrs =
            NgffMetadataBuilder.omeMetadata(backend.readGroupJson(imageGroup));
      Object msObj = attrs.get("multiscales");
      if (!(msObj instanceof List) || ((List<?>) msObj).isEmpty()) {
         return;
      }
      @SuppressWarnings("unchecked")
      Map<String, Object> ms = (Map<String, Object>) ((List<?>) msObj).get(0);
      @SuppressWarnings("unchecked")
      List<Map<String, Object>> axesList = (List<Map<String, Object>>) ms.get("axes");
      @SuppressWarnings("unchecked")
      List<Map<String, Object>> datasets = (List<Map<String, Object>>) ms.get("datasets");
      this.numResLevels = datasets.size();

      List<AxisInfo> nonSpatial = new ArrayList<>();
      for (int i = 0; i < axesList.size() - 2; i++) {
         Map<String, Object> a = axesList.get(i);
         String an = String.valueOf(a.get("name"));
         DimensionType type = inferType(an);
         Object t = a.get("type");
         if (t != null) {
            type = ngffToType(String.valueOf(t));
         }
         AxisInfo.Builder b = AxisInfo.builder(an).type(type);
         if (a.get("unit") != null) {
            b.unit(String.valueOf(a.get("unit")));
         }
         nonSpatial.add(b.build());
      }
      this.nonSpatialAxes = nonSpatial;

      // Open level-0 array to learn dtype + full width/height.
      String rel = multiPosition ? imageGroup + "/0" : "0";
      String arrayId = rel;
      backend.openArray(arrayId, rel);
      long[] shape = backend.getShape(arrayId);
      this.fullHeight = (int) shape[shape.length - 2];
      this.fullWidth = (int) shape[shape.length - 1];
      this.pixelType = PixelType.fromZarrDtype(backend.getDtype(arrayId));

      // Recover the base pixel size and spatial unit from the existing level-0 transform so that
      // re-emitting the multiscales metadata (when adding levels on reopen) preserves calibration.
      recoverSpatialCalibration(datasets, axesList);

      // Rebuild the key index from the per-image metadata sidecar. Every recorded image exists at
      // every already-written level, so seed all of them (back-filling a new level reads level-1).
      rebuildKeyIndexFromSidecar();

      // Mark existing positions initialized WITHOUT recreating their arrays (they are on disk and
      // opened lazily), so setMaxResolutionLevel can back-fill new levels for them on reopen.
      if (multiPosition) {
         try (java.util.stream.Stream<Path> s = Files.list(root)) {
            s.filter(Files::isDirectory)
                  .map(p -> p.getFileName().toString())
                  .filter(n -> n.chars().allMatch(Character::isDigit))
                  .filter(n -> Files.exists(root.resolve(n).resolve("zarr.json")))
                  .forEach(n -> initializedPositions.add(Integer.parseInt(n)));
         }
      } else {
         initializedPositions.add(0);
      }
      this.layoutResolved = true;
   }

   /** Recover base pixel size (y,x) and spatial unit from the loaded multiscales, into config. */
   private void recoverSpatialCalibration(List<Map<String, Object>> datasets,
                                          List<Map<String, Object>> axesList) {
      try {
         @SuppressWarnings("unchecked")
         List<Map<String, Object>> cts =
               (List<Map<String, Object>>) datasets.get(0).get("coordinateTransformations");
         @SuppressWarnings("unchecked")
         List<Number> scale = (List<Number>) cts.get(0).get("scale");
         double py = scale.get(scale.size() - 2).doubleValue();
         double px = scale.get(scale.size() - 1).doubleValue();
         String unit = config.getSpatialUnit();
         Object u = axesList.get(axesList.size() - 2).get("unit");
         if (u != null) {
            unit = String.valueOf(u);
         }
         config.pixelSize(py, px).spatialUnit(unit);
      } catch (Exception ignore) {
         // Keep defaults if the transform is missing or malformed.
      }
   }

   private void rebuildKeyIndexFromSidecar() {
      // The sidecar (already parsed by PerImageMetadataStore on open — no need to re-read the
      // file) holds every recorded image. Each was written at every already-existing level
      // during acquisition, so seed the key set at all current levels; this lets a reopened
      // dataset back-fill a newly requested level from the level below it.
      Set<String> recorded = perImageMeta.keySet();
      for (int level = 0; level < Math.max(1, numResLevels); level++) {
         Set<String> keys = ConcurrentHashMap.newKeySet();
         keys.addAll(recorded);
         keysByLevel.put(level, keys);
      }
   }

   private String firstPositionGroup() throws IOException {
      try (java.util.stream.Stream<Path> s = Files.list(root)) {
         return s.filter(Files::isDirectory)
               .map(p -> p.getFileName().toString())
               .filter(n -> Files.exists(root.resolve(n).resolve("zarr.json")))
               .filter(n -> n.chars().allMatch(Character::isDigit))
               .sorted()
               .findFirst()
               .orElse(null);
      }
   }

   private static DimensionType ngffToType(String ngff) {
      switch (ngff) {
         case "time": return DimensionType.TIME;
         case "channel": return DimensionType.CHANNEL;
         case "space": return DimensionType.SPACE;
         default: return DimensionType.OTHER;
      }
   }

   // -------------------------------------------------------------------------
   // Bounds
   // -------------------------------------------------------------------------

   @Override
   public int[] getImageBounds() {
      return new int[]{0, 0, fullWidth, fullHeight};
   }

   // -------------------------------------------------------------------------
   // Small helpers
   // -------------------------------------------------------------------------

   private int posIndexOf(Map<String, Object> axes) {
      return multiPosition ? AxesKey.intValue(axes, config.getPositionAxis(), 0) : 0;
   }

   private int levelWidth(int level) {
      int w = fullWidth;
      for (int i = 0; i < level; i++) {
         w = Downsampler.downWidth(w);
      }
      return w;
   }

   private int levelHeight(int level) {
      int h = fullHeight;
      for (int i = 0; i < level; i++) {
         h = Downsampler.downHeight(h);
      }
      return h;
   }

   private String groupPath(int posIndex) {
      return multiPosition ? String.valueOf(posIndex) : "";
   }

   private String relPath(int posIndex, int level) {
      String gp = groupPath(posIndex);
      return gp.isEmpty() ? String.valueOf(level) : gp + "/" + level;
   }

   private String arrayId(int posIndex, int level) {
      return relPath(posIndex, level);
   }

   private static String pendingKey(int level, String axesKey) {
      return level + " " + axesKey;
   }

   private static Path uniquify(Path candidate) {
      if (!Files.exists(candidate)) {
         return candidate;
      }
      String base = candidate.getFileName().toString().replace(".ome.zarr", "");
      Path parent = candidate.getParent();
      for (int i = 1; ; i++) {
         Path p = parent.resolve(base + "_" + i + ".ome.zarr");
         if (!Files.exists(p)) {
            return p;
         }
      }
   }
}
