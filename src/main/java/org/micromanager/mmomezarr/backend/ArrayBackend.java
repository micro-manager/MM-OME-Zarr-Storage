package org.micromanager.mmomezarr.backend;

import java.util.Map;

/**
 * Storage-engine abstraction: creates, grows, writes and reads N-dimensional arrays and
 * writes group metadata, without any knowledge of OME-NGFF semantics. This is the seam that
 * lets {@link org.micromanager.mmomezarr.OMEZarrStorage} target a different engine (e.g. a
 * future native/tensorstore backend) than the default {@link ZarrJavaBackend}.
 *
 * <p>Arrays are identified by an opaque string id chosen by the caller. Each id maps to a
 * relative on-disk path (an OME-Zarr array such as {@code posName/0}).
 *
 * <p>Implementations must be safe for a single writer thread with concurrent readers: read
 * methods may be called from other threads while writes proceed.
 */
public interface ArrayBackend extends AutoCloseable {

   /**
    * Create a new array for writing.
    *
    * @param arrayId       opaque id used in subsequent calls
    * @param relPath       path relative to the dataset root (forward-slash separated)
    * @param shape         initial shape
    * @param chunkShape    chunk shape (same rank as shape)
    * @param shardShape    shard shape (a whole number of chunks along each dimension), or
    *                      null for no sharding
    * @param dtype         Zarr dtype string, e.g. {@code "uint16"}
    * @param compressionId codec id ({@code "zstd"}, {@code "blosc-zstd"}, {@code "blosc-lz4"},
    *                      or {@code "none"})
    * @param dimensionNames name of each dimension (same rank as shape), or null for none
    */
   void createArray(String arrayId, String relPath, long[] shape, int[] chunkShape,
                    int[] shardShape, String dtype, String compressionId,
                    String[] dimensionNames) throws Exception;

   /** Open an existing array for reading (read-only load path). */
   void openArray(String arrayId, String relPath) throws Exception;

   boolean hasArray(String arrayId);

   long[] getShape(String arrayId);

   /** Zarr dtype string of an open array (same form as passed to {@link #createArray}). */
   String getDtype(String arrayId);

   /** Grow the array so every dimension is at least {@code minShape}; no-op if already big enough. */
   void ensureShape(String arrayId, long[] minShape) throws Exception;

   /**
    * Write a contiguous block of pixels.
    *
    * @param offset     block start offset (full rank)
    * @param blockShape block extent (full rank); product must equal the pixel count
    * @param pixels     primitive array ({@code byte[]}, {@code short[]} or {@code float[]})
    */
   void writeBlock(String arrayId, long[] offset, int[] blockShape, Object pixels) throws Exception;

   /**
    * Read a contiguous block of pixels as a primitive array.
    *
    * @return a fresh primitive array of {@code product(blockShape)} elements, row-major
    */
   Object readBlock(String arrayId, long[] offset, int[] blockShape) throws Exception;

   /** Write (or overwrite) the {@code zarr.json} for a group, atomically. */
   void writeGroupJson(String relGroupPath, Map<String, Object> attributes) throws Exception;

   /** Read a group's {@code attributes} map, or an empty map if absent. */
   Map<String, Object> readGroupJson(String relGroupPath) throws Exception;

   /** Flush any buffered state to durable storage. */
   void flush() throws Exception;

   @Override
   void close();
}
