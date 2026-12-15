package org.micromanager.mmomezarr.backend;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.zarr.zarrjava.store.StoreHandle;
import dev.zarr.zarrjava.v3.Array;
import dev.zarr.zarrjava.v3.ArrayMetadata;
import dev.zarr.zarrjava.v3.DataType;
import dev.zarr.zarrjava.v3.codec.Codec;
import dev.zarr.zarrjava.v3.codec.CodecBuilder;

import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Function;

/**
 * Default {@link ArrayBackend} built on zarr-java (Zarr v3), writing through an
 * {@link AtomicFilesystemStore} so chunk and metadata writes are crash- and reader-safe.
 *
 * <p>Group {@code zarr.json} files are written directly with Jackson (rather than via a
 * zarr-java {@code Group}) to avoid the root store-handle ambiguity present in zarr-java
 * 0.0.4 — the same workaround used by the sibling {@code ome-writersJ} project.
 */
public final class ZarrJavaBackend implements ArrayBackend {

   private static final ObjectMapper MAPPER = new ObjectMapper();
   private static final TypeReference<Map<String, Object>> MAP_TYPE =
         new TypeReference<Map<String, Object>>() { };

   private final Path root;
   private final AtomicFilesystemStore store;
   private final Map<String, Array> arrays = new ConcurrentHashMap<>();

   public ZarrJavaBackend(Path root) {
      this.root = root;
      this.store = new AtomicFilesystemStore(root);
   }

   @Override
   public void createArray(String arrayId, String relPath, long[] shape, int[] chunkShape,
                           int[] shardShape, String dtype, String compressionId,
                           String[] dimensionNames)
         throws Exception {
      DataType dataType = DataType.valueOf(dtype.toUpperCase());
      final String comp = compressionId;
      // With sharding, the chunk grid of the array is made of shards (one file each), and
      // the sharding codec divides each shard into the chunks proper.
      final int[] innerChunkShape = chunkShape;
      Function<CodecBuilder, CodecBuilder> codecFn = shardShape != null
            ? c -> c.withSharding(innerChunkShape, inner -> configureCodecs(inner, comp))
            : c -> configureCodecs(c, comp);

      Codec[] codecs = codecFn.apply(new CodecBuilder(dataType)).build();
      CodecFixes.replaceIn(codecs);

      dev.zarr.zarrjava.v3.ArrayMetadataBuilder builder = Array.metadataBuilder()
            .withShape(shape)
            .withDataType(dataType)
            .withChunkShape(shardShape != null ? shardShape : chunkShape)
            .withFillValue(0)
            .withCodecs(codecs);
      if (dimensionNames != null) {
         builder = builder.withDimensionNames(dimensionNames);
      }
      ArrayMetadata meta = builder.build();

      StoreHandle handle = store.resolve(relPath);
      Array array = Array.create(handle, meta, true /* existsOk */);
      arrays.put(arrayId, array);
   }

   @Override
   public void openArray(String arrayId, String relPath) throws Exception {
      StoreHandle handle = store.resolve(relPath);
      // Rebuild the array around the metadata read from disk, with the codecs of zarr-java
      // 0.0.4 that have defects replaced (see CodecFixes).
      ArrayMetadata meta = Array.open(handle).metadata;
      CodecFixes.replaceIn(meta.codecs);
      arrays.put(arrayId, new OpenedArray(handle, meta));
   }

   /** Gives access to the constructor of a zarr-java array for metadata already read. */
   private static final class OpenedArray extends Array {
      OpenedArray(StoreHandle handle, ArrayMetadata metadata) throws Exception {
         super(handle, metadata);
      }
   }

   @Override
   public boolean hasArray(String arrayId) {
      return arrays.containsKey(arrayId);
   }

   @Override
   public long[] getShape(String arrayId) {
      return array(arrayId).metadata.shape.clone();
   }

   @Override
   public String getDtype(String arrayId) {
      return array(arrayId).metadata.dataType.getValue();
   }

   @Override
   public synchronized void ensureShape(String arrayId, long[] minShape) throws Exception {
      Array array = array(arrayId);
      long[] current = array.metadata.shape;
      boolean needsResize = false;
      long[] newShape = Arrays.copyOf(current, current.length);
      for (int i = 0; i < minShape.length; i++) {
         if (minShape[i] > newShape[i]) {
            newShape[i] = minShape[i];
            needsResize = true;
         }
      }
      if (needsResize) {
         arrays.put(arrayId, array.resize(newShape));
      }
   }

   @Override
   public void writeBlock(String arrayId, long[] offset, int[] blockShape, Object pixels)
         throws Exception {
      Array array = array(arrayId);
      ucar.ma2.DataType ma2 = array.metadata.dataType.getMA2DataType();
      ucar.ma2.Array data = ucar.ma2.Array.factory(ma2, blockShape, pixels);
      array.write(offset, data);
   }

   @Override
   public Object readBlock(String arrayId, long[] offset, int[] blockShape) throws Exception {
      Array array = array(arrayId);
      ucar.ma2.Array data = array.read(offset, blockShape);
      // read() returns a fresh canonical-order array, so this returns its backing storage
      // directly instead of copying the whole plane (falls back to a copy if non-canonical).
      return data.get1DJavaArray(data.getDataType());
   }

   @Override
   public void writeGroupJson(String relGroupPath, Map<String, Object> attributes)
         throws Exception {
      Map<String, Object> doc = new LinkedHashMap<>();
      doc.put("zarr_format", 3);
      doc.put("node_type", "group");
      doc.put("attributes", attributes == null ? new LinkedHashMap<>() : attributes);
      byte[] json = MAPPER.writeValueAsBytes(doc);
      store.set(groupKeys(relGroupPath), ByteBuffer.wrap(json));
   }

   @Override
   public Map<String, Object> readGroupJson(String relGroupPath) throws Exception {
      ByteBuffer buf = store.get(groupKeys(relGroupPath));
      if (buf == null) {
         return new LinkedHashMap<>();
      }
      byte[] bytes = new byte[buf.remaining()];
      buf.duplicate().get(bytes);
      Map<String, Object> doc = MAPPER.readValue(bytes, MAP_TYPE);
      Object attrs = doc.get("attributes");
      if (attrs instanceof Map) {
         @SuppressWarnings("unchecked")
         Map<String, Object> m = (Map<String, Object>) attrs;
         return m;
      }
      return new LinkedHashMap<>();
   }

   @Override
   public void flush() {
      // Writes go straight to disk via the atomic store; nothing to flush.
   }

   @Override
   public void close() {
      arrays.clear();
   }

   Path getRoot() {
      return root;
   }

   private Array array(String arrayId) {
      Array a = arrays.get(arrayId);
      if (a == null) {
         throw new IllegalStateException("No array with id: " + arrayId);
      }
      return a;
   }

   private static String[] groupKeys(String relGroupPath) {
      if (relGroupPath == null || relGroupPath.isEmpty() || relGroupPath.equals(".")) {
         return new String[]{"zarr.json"};
      }
      return new String[]{relGroupPath, "zarr.json"};
   }

   private static CodecBuilder configureCodecs(CodecBuilder c, String compressionId) {
      if (compressionId == null || compressionId.equalsIgnoreCase("none")) {
         return c;
      }
      switch (compressionId.toLowerCase()) {
         case "zstd":       return c.withZstd(3);
         case "blosc-zstd": return c.withBlosc("zstd", 3);
         case "blosc-lz4":  return c.withBlosc("lz4", 3);
         default:           return c;
      }
   }

   /** Unmodifiable snapshot of known array ids (for diagnostics/tests). */
   Map<String, Array> arraysView() {
      return Collections.unmodifiableMap(arrays);
   }
}
