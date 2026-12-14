package org.micromanager.mmomezarr.backend;

import dev.zarr.zarrjava.v3.codec.Codec;
import dev.zarr.zarrjava.v3.codec.core.BytesCodec;
import dev.zarr.zarrjava.v3.codec.core.ShardingIndexedCodec;
import dev.zarr.zarrjava.v3.codec.core.ZstdCodec;

/**
 * Puts corrected codecs in place of the zarr-java 0.0.4 codecs that have defects:
 * {@link FloatSafeBytesCodec} and {@link SliceSafeZstdCodec}.
 *
 * <p>The replacement is made in the codec chains of the arrays this library creates and
 * opens. zarr-java's registry of codecs, which is global to the JVM, is left alone, so other
 * users of zarr-java in the same JVM are not affected. The arrays on disk are the same.
 */
final class CodecFixes {

   private CodecFixes() { }

   /**
    * Replaces the codecs in a chain, including those inside a sharding codec (which holds its
    * inner chains in arrays). To be called before zarr-java builds an array from the chain.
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
         } else if (codec instanceof ZstdCodec && !(codec instanceof SliceSafeZstdCodec)) {
            codecs[i] = new SliceSafeZstdCodec(((ZstdCodec) codec).configuration);
         }
      }
   }
}
