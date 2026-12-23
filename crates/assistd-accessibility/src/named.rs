//! The macro behind the enums that mirror an AT-SPI numbering.

/// Defines a fieldless enum whose variants each carry their AT-SPI number
/// and name, with `ALL`, `from_wire` and `name`.
macro_rules! named_enum {
    (
        $(#[$meta:meta])*
        $visibility:vis enum $name:ident {
            $($variant:ident = $number:literal, $label:literal;)*
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        $visibility enum $name {
            $($variant = $number,)*
        }

        impl $name {
            /// Every variant, in AT-SPI's order.
            pub const ALL: &[Self] = &[$(Self::$variant,)*];

            /// The variant AT-SPI numbers `number`, `None` for a number
            /// this table does not hold.
            pub fn from_wire(number: u32) -> Option<Self> {
                match number {
                    $($number => Some(Self::$variant),)*
                    _ => None,
                }
            }

            /// The AT-SPI name, in lower case with spaces.
            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)*
                }
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.name())
            }
        }
    };
}

pub(crate) use named_enum;
