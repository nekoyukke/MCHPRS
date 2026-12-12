//! Known two-input analog formulas that a 256-entry table can be fitted
//! to. Fitting is exact: a formula is only reported if it reproduces the
//! table for all 256 input pairs. A fitted formula is cheaper to store
//! and evaluate than a table, and names the operation the abstracted
//! part performs (`a + b`, `a - b`, a logic operation, ...).

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnalogFormula {
    /// `min(a + b, 15)`
    AddCap,
    /// `max(a - b, 0)`
    SubFloor,
    /// `max(b - a, 0)`
    SubFloorRev,
    Min,
    Max,
    BitAnd,
    BitOr,
    BitXor,
    /// `a` if `a >= b`, else 0 (comparator compare mode)
    Compare,
    /// `b` if `b >= a`, else 0
    CompareRev,
}

impl AnalogFormula {
    pub const ALL: [AnalogFormula; 10] = [
        AnalogFormula::AddCap,
        AnalogFormula::SubFloor,
        AnalogFormula::SubFloorRev,
        AnalogFormula::Min,
        AnalogFormula::Max,
        AnalogFormula::BitAnd,
        AnalogFormula::BitOr,
        AnalogFormula::BitXor,
        AnalogFormula::Compare,
        AnalogFormula::CompareRev,
    ];

    pub fn eval(self, a: u8, b: u8) -> u8 {
        match self {
            AnalogFormula::AddCap => a.saturating_add(b).min(15),
            AnalogFormula::SubFloor => a.saturating_sub(b),
            AnalogFormula::SubFloorRev => b.saturating_sub(a),
            AnalogFormula::Min => a.min(b),
            AnalogFormula::Max => a.max(b),
            AnalogFormula::BitAnd => a & b,
            AnalogFormula::BitOr => a | b,
            AnalogFormula::BitXor => a ^ b,
            AnalogFormula::Compare => {
                if a >= b {
                    a
                } else {
                    0
                }
            }
            AnalogFormula::CompareRev => {
                if b >= a {
                    b
                } else {
                    0
                }
            }
        }
    }

    /// The 256-entry table of this formula, indexed by `a * 16 + b`.
    pub fn table(self) -> Box<[u8; 256]> {
        let mut table = Box::new([0u8; 256]);
        for a in 0..16u8 {
            for b in 0..16u8 {
                table[a as usize * 16 + b as usize] = self.eval(a, b);
            }
        }
        table
    }

    /// Find a formula that exactly reproduces `table`, if one exists.
    pub fn fit(table: &[u8; 256]) -> Option<AnalogFormula> {
        AnalogFormula::ALL.into_iter().find(|formula| {
            (0..16u8).all(|a| {
                (0..16u8).all(|b| table[a as usize * 16 + b as usize] == formula.eval(a, b))
            })
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            AnalogFormula::AddCap => "add_cap",
            AnalogFormula::SubFloor => "sub_floor",
            AnalogFormula::SubFloorRev => "sub_floor_rev",
            AnalogFormula::Min => "min_ab",
            AnalogFormula::Max => "max_ab",
            AnalogFormula::BitAnd => "bit_and",
            AnalogFormula::BitOr => "bit_or",
            AnalogFormula::BitXor => "bit_xor",
            AnalogFormula::Compare => "compare_ab",
            AnalogFormula::CompareRev => "compare_ba",
        }
    }

    pub fn from_name(name: &str) -> Option<AnalogFormula> {
        AnalogFormula::ALL
            .into_iter()
            .find(|formula| formula.name() == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_formula_fits_its_own_table() {
        for formula in AnalogFormula::ALL {
            assert_eq!(AnalogFormula::fit(&formula.table()), Some(formula));
            assert_eq!(AnalogFormula::from_name(formula.name()), Some(formula));
        }
    }

    #[test]
    fn fit_rejects_non_formula_tables() {
        // a + b without the cap, wrapped modulo 16: not a known formula.
        let mut table = [0u8; 256];
        for a in 0..16u8 {
            for b in 0..16u8 {
                table[a as usize * 16 + b as usize] = (a + b) % 16;
            }
        }
        assert_eq!(AnalogFormula::fit(&table), None);
    }

    #[test]
    fn eval_matches_redstone_operations() {
        assert_eq!(AnalogFormula::AddCap.eval(9, 9), 15);
        assert_eq!(AnalogFormula::AddCap.eval(9, 5), 14);
        assert_eq!(AnalogFormula::SubFloor.eval(5, 9), 0);
        assert_eq!(AnalogFormula::SubFloorRev.eval(5, 9), 4);
        assert_eq!(AnalogFormula::Compare.eval(9, 5), 9);
        assert_eq!(AnalogFormula::Compare.eval(5, 9), 0);
    }
}
