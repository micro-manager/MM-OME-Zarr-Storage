package org.micromanager.mmomezarr;

/**
 * On-disk format version, kept deliberately separate from the library artifact version
 * (following the NDTiffStorage convention). This describes the layout and metadata
 * conventions written by {@link OMEZarrStorage}, not the Maven version of the jar.
 */
public final class Version {

   private Version() { }

   /** OME-NGFF specification version, written into the {@code ome} block of each group. */
   public static final String NGFF_VERSION = "0.5";

   /** Zarr format written (Zarr v3). */
   public static final int ZARR_FORMAT = 3;

   /**
    * Layout/convention version of this library's on-disk output.
    *
    * <p>1.1: the OME-NGFF metadata is under the {@code ome} attribute, arrays carry
    * {@code dimension_names}, and a multi-position dataset has an {@code OME} group that
    * lists its positions, making the output valid OME-NGFF 0.5. Datasets of format 1.0, which
    * had the OME-NGFF metadata directly in the attributes, are still read.
    */
   public static final int MAJOR = 1;
   public static final int MINOR = 1;
}
