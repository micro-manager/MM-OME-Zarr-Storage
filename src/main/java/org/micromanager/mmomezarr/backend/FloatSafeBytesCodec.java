package org.micromanager.mmomezarr.backend;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.annotation.JsonTypeName;
import dev.zarr.zarrjava.v3.codec.Codec;
import dev.zarr.zarrjava.v3.codec.core.BytesCodec;
import dev.zarr.zarrjava.v3.codec.core.ShardingIndexedCodec;

import java.nio.ByteBuffer;

/**
 * The Zarr {@code bytes} codec, with encoding of 32-bit floating point arrays added.
 *
 * <p>zarr-java 0.0.4 encodes an array with {@code ucar.ma2.Array.getDataAsByteBuffer(ByteOrder)},
 * which {@code ucar.ma2.ArrayFloat} does not implement: writing a {@code float32} array fails
 * with an {@code UnsupportedOperationException}. (Decoding works.) This codec converts floats
 * itself and leaves everything else to zarr-java. It is the same codec on disk
 * ({@code "name": "bytes"}), so the arrays are read by any Zarr implementation.
 *
 * <p>It is put in place of zarr-java's codec in the arrays this library creates and opens
 * ({@link #replaceIn}). zarr-java's registry of codecs, which is global to the JVM, is left
 * alone, so other users of zarr-java in the same JVM are not affected.
 *
 * <p>Can be removed once the library moves to a zarr-java version that encodes floats.
 */
@JsonTypeName("bytes") // written to zarr.json under the name of the codec it stands in for
public final class FloatSafeBytesCodec extends BytesCodec {

   @JsonCreator
   public FloatSafeBytesCodec(
         @JsonProperty(value = "configuration", required = true) Configuration configuration) {
      super(configuration);
   }

   /**
    * Replaces every {@code bytes} codec in a codec chain by this one, including those inside
    * a sharding codec (which holds its inner chains in arrays). To be called before zarr-java
    * builds an array from the chain.
    */
   static void replaceIn(Codec[] codecs) {
      for (int i = 0; i < codecs.length; i++) {
         Codec codec = codecs[i];
         if (codec instanceof ShardingIndexedCodec) {
            ShardingIndexedCodec.Configuration config =
                  ((ShardingIndexedCodec) codec).configuration;
            replaceIn(config.codecs);
            replaceIn(config.indexCodecs);
         } else if (codec instanceof BytesCodec && !(codec instanceof FloatSafeBytesCodec)) {
            codecs[i] = new FloatSafeBytesCodec(((BytesCodec) codec).configuration);
         }
      }
   }

   @Override
   public ByteBuffer encode(ucar.ma2.Array chunkArray) {
      if (chunkArray.getDataType() != ucar.ma2.DataType.FLOAT) {
         return super.encode(chunkArray);
      }
      // The values in logical (row-major) order: the backing array itself when the array is
      // not a view, a copy otherwise.
      float[] values = (float[]) chunkArray.get1DJavaArray(ucar.ma2.DataType.FLOAT);
      ByteBuffer bytes = ByteBuffer.allocate(values.length * 4)
            .order(configuration.endian.getByteOrder());
      bytes.asFloatBuffer().put(values);
      return bytes;
   }
}
