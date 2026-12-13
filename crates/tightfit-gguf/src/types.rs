//! Tensor types that occur in the supported models. Other ggml types are deliberately not supported.

macro_rules! types {
    ($($name:ident = $id:literal, $block:literal weights, $bytes:literal bytes;)*) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum GgmlType { $($name = $id,)* }

        impl GgmlType {
            pub const ALL: &'static [GgmlType] = &[$(GgmlType::$name,)*];

            pub fn from_id(id: u32) -> Option<Self> {
                match id { $($id => Some(Self::$name),)* _ => None }
            }
            /// Number of weights in one block
            pub const fn block_len(self) -> usize {
                match self { $(Self::$name => $block,)* }
            }
            /// Number of bytes in one block
            pub const fn block_bytes(self) -> usize {
                match self { $(Self::$name => $bytes,)* }
            }
        }
    };
}

types! {
    F32 = 0, 1 weights, 4 bytes;
    F16 = 1, 1 weights, 2 bytes;
    Q8_0 = 8, 32 weights, 34 bytes;
    Q4_K = 12, 256 weights, 144 bytes;
    Q5_K = 13, 256 weights, 176 bytes;
    Q6_K = 14, 256 weights, 210 bytes;
    IQ2_XXS = 16, 256 weights, 66 bytes;
    IQ2_XS = 17, 256 weights, 74 bytes;
    IQ3_XXS = 18, 256 weights, 98 bytes;
    IQ1_S = 19, 256 weights, 50 bytes;
    IQ4_NL = 20, 32 weights, 18 bytes;
    IQ3_S = 21, 256 weights, 110 bytes;
    IQ2_S = 22, 256 weights, 82 bytes;
    IQ4_XS = 23, 256 weights, 136 bytes;
    IQ1_M = 29, 256 weights, 56 bytes;
    BF16 = 30, 1 weights, 2 bytes;
    Q2_0 = 42, 64 weights, 18 bytes;
}

impl GgmlType {
    /// Size in bytes for `n` weights; `None` if `n` is not a multiple of the block or the size does not fit
    pub fn size_of(self, n: usize) -> Option<usize> {
        if !n.is_multiple_of(self.block_len()) {
            return None;
        }
        (n / self.block_len()).checked_mul(self.block_bytes())
    }
}
