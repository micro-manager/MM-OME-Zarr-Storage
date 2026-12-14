package org.micromanager.mmomezarr.backend;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.annotation.JsonTypeName;
import com.github.luben.zstd.Zstd;
import com.github.luben.zstd.ZstdCompressCtx;
import dev.zarr.zarrjava.ZarrException;
import dev.zarr.zarrjava.v3.codec.core.ZstdCodec;

import java.nio.ByteBuffer;

/**
 * The Zarr {@code zstd} codec, made to work on a buffer that is a slice of a larger one.
 *
 * <p>zarr-java 0.0.4 compresses and decompresses the whole array behind the buffer it is
 * given ({@code ByteBuffer.array()}), ignoring the buffer's position and limit. That is right
 * for a chunk that has a file of its own, but a chunk inside a shard is handed over as a slice
 * of the shard: decompression then fails with "Src size is incorrect". This codec works on
 * the bytes the buffer actually designates. It is the same codec on disk
 * ({@code "name": "zstd"}).
 *
 * <p>Put in place of zarr-java's codec by {@link CodecFixes}. Can be removed once the library
 * moves to a zarr-java version without this problem.
 */
@JsonTypeName("zstd") // written to zarr.json under the name of the codec it stands in for
public final class SliceSafeZstdCodec extends ZstdCodec {

   @JsonCreator(mode = JsonCreator.Mode.PROPERTIES)
   public SliceSafeZstdCodec(
         @JsonProperty(value = "configuration", required = true) Configuration configuration) {
      super(configuration);
   }

   private static byte[] remainingBytes(ByteBuffer buffer) {
      byte[] bytes = new byte[buffer.remaining()];
      buffer.duplicate().get(bytes);
      return bytes;
   }

   @Override
   public ByteBuffer decode(ByteBuffer compressedBytes) throws ZarrException {
      byte[] compressed = remainingBytes(compressedBytes);
      long originalSize = Zstd.decompressedSize(compressed);
      if (originalSize == 0) {
         throw new ZarrException("Failed to get decompressed size");
      }
      return ByteBuffer.wrap(Zstd.decompress(compressed, (int) originalSize));
   }

   @Override
   public ByteBuffer encode(ByteBuffer chunkBytes) throws ZarrException {
      byte[] bytes = remainingBytes(chunkBytes);
      try (ZstdCompressCtx ctx = new ZstdCompressCtx()) {
         ctx.setLevel(configuration.level);
         ctx.setChecksum(configuration.checksum);
         return ByteBuffer.wrap(ctx.compress(bytes));
      }
   }
}
