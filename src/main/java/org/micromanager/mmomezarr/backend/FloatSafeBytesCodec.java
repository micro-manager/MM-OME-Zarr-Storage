package org.micromanager.mmomezarr.backend;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.annotation.JsonTypeName;
import dev.zarr.zarrjava.v3.codec.core.BytesCodec;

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
 * <p>Put in place of zarr-java's codec by {@link CodecFixes}. Can be removed once the library moves to a zarr-java version that encodes floats.
 */
@JsonTypeName("bytes") // written to zarr.json under the name of the codec it stands in for
public final class FloatSafeBytesCodec extends BytesCodec {

   @JsonCreator
   public FloatSafeBytesCodec(
         @JsonProperty(value = "configuration", required = true) Configuration configuration) {
      super(configuration);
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
