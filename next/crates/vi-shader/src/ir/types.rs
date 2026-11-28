//! The data types of an op, read from its opcode's name: AMD names carry
//! them as suffixes (`v_cvt_f32_u32`: an `f32` from a `u32`). The first
//! type token is the result's, the last the operands'. Compares produce a
//! lane mask (vector) or SCC (scalar) from operands of their type.

use crate::isa::{Encoding, Instruction};

/// A data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    /// No type in the name (moves of whole dwords, memory, control).
    Untyped,
    /// Bits of 16, 32 or 64.
    B16,
    /// 32 bits.
    B32,
    /// 64 bits.
    B64,
    /// Signed 8-bit.
    I8,
    /// Signed 16-bit.
    I16,
    /// Signed 32-bit.
    I32,
    /// Signed 64-bit.
    I64,
    /// Unsigned 8-bit.
    U8,
    /// Unsigned 16-bit.
    U16,
    /// Unsigned 32-bit.
    U32,
    /// Unsigned 64-bit.
    U64,
    /// Half float.
    F16,
    /// Float.
    F32,
    /// Double.
    F64,
    /// A lane mask: one bit per lane.
    Mask,
    /// The scalar condition code.
    Bit,
}

/// The type tokens of opcode names.
const TOKENS: [(&str, DataType); 15] = [
    ("b16", DataType::B16),
    ("b32", DataType::B32),
    ("b64", DataType::B64),
    ("i8", DataType::I8),
    ("i16", DataType::I16),
    ("i32", DataType::I32),
    ("i64", DataType::I64),
    ("u8", DataType::U8),
    ("u16", DataType::U16),
    ("u32", DataType::U32),
    ("u64", DataType::U64),
    ("f16", DataType::F16),
    ("f32", DataType::F32),
    ("f64", DataType::F64),
    ("i24", DataType::I32),
];

/// What an op computes from what.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OpType {
    /// The result's type.
    pub result: DataType,
    /// The operands' type.
    pub operand: DataType,
}

impl OpType {
    /// The types of `inst`.
    #[must_use]
    pub fn of(inst: &Instruction) -> OpType {
        of_name(inst.encoding, inst.name())
    }
}

/// The types of an opcode `name` of `encoding`.
#[must_use]
pub(crate) fn of_name(encoding: Encoding, name: &str) -> OpType {
    let mut found = name
        .split('_')
        .filter_map(|t| TOKENS.iter().find(|(k, _)| *k == t).map(|(_, d)| *d));
    let first = found.next().unwrap_or(DataType::Untyped);
    let last = found.next_back().unwrap_or(first);
    let compare =
        name.starts_with("v_cmp") || name.starts_with("s_cmp") || name.starts_with("s_bitcmp");
    let result = match (compare, encoding) {
        (true, Encoding::Sopc | Encoding::Sopk) => DataType::Bit,
        (true, _) => DataType::Mask,
        (false, _) => first,
    };
    OpType {
        result,
        operand: last,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_give_result_and_operand_types() {
        let t = |e, n| of_name(e, n);
        assert_eq!(
            t(Encoding::Vop1, "v_cvt_f32_u32"),
            OpType {
                result: DataType::F32,
                operand: DataType::U32
            }
        );
        assert_eq!(t(Encoding::Vop2, "v_add_f32").result, DataType::F32);
        assert_eq!(t(Encoding::Vop2, "v_add_f32").operand, DataType::F32);
        assert_eq!(t(Encoding::Vopc, "v_cmp_lt_f32").result, DataType::Mask);
        assert_eq!(t(Encoding::Vopc, "v_cmp_lt_f32").operand, DataType::F32);
        assert_eq!(t(Encoding::Sopc, "s_cmp_eq_u32").result, DataType::Bit);
        assert_eq!(t(Encoding::Sop1, "s_bcnt1_i32_b64").operand, DataType::B64);
        assert_eq!(
            t(Encoding::Smem, "s_load_dwordx4").result,
            DataType::Untyped
        );
    }
}
