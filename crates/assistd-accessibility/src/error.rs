//! Typed error for the calls on the accessibility bus, and what a failed
//! D-Bus call says about the node it was sent to.

use std::io::ErrorKind;
use std::time::Duration;

use zbus::fdo;

use crate::CALL_TIMEOUT;

/// Why a call on the accessibility bus failed.
#[derive(thiserror::Error, Debug)]
pub enum AccessibilityError {
    /// The first connect failed, or the supervisor is reconnecting.
    #[error("accessibility bus not connected")]
    NotConnected,

    /// The node, or the app that held it, has left the bus. A reference to
    /// it will not work again; the window has to be read anew.
    #[error("the element no longer exists")]
    NodeGone,

    /// The node exists and lacks the named AT-SPI interface.
    #[error("the element does not offer {0}")]
    NotOffered(&'static str),

    /// The app answered the call named by `op` with a refusal.
    #[error("the app refused {op}")]
    Refused { op: &'static str },

    /// The call named by `op` was not answered in time.
    #[error("{op} was not answered within {after:?}")]
    Timeout { op: &'static str, after: Duration },

    /// The acting call named by `op` was sent and not answered in time, so
    /// the app may have done it.
    #[error("{op} was not answered within {after:?} and may have been done")]
    MaybeDone { op: &'static str, after: Duration },

    /// The call named by `op` failed on the bus.
    #[error("{op}: {source}")]
    Bus {
        op: &'static str,
        #[source]
        source: Box<fdo::Error>,
    },
}

pub type AccessibilityResult<T> = Result<T, AccessibilityError>;

/// A failed call, by what it says about its target.
pub(crate) enum Failure {
    /// The object, or the name it was asked for under, is not on the bus.
    Gone(Box<fdo::Error>),
    /// The app answered with an error. GTK 4 answers `UnknownMethod` for
    /// an object that is gone and for an interface it lacks alike.
    Answered(Box<fdo::Error>),
    Transport(AccessibilityError),
}

impl Failure {
    pub(crate) fn of(op: &'static str, error: zbus::Error) -> Self {
        match fdo::Error::from(error) {
            gone @ (fdo::Error::UnknownObject(_)
            | fdo::Error::ServiceUnknown(_)
            | fdo::Error::NameHasNoOwner(_)
            | fdo::Error::NoReply(_)) => Self::Gone(Box::new(gone)),
            fdo::Error::ZBus(zbus::Error::InputOutput(io)) => {
                Self::Transport(if io.kind() == ErrorKind::TimedOut {
                    AccessibilityError::Timeout {
                        op,
                        after: CALL_TIMEOUT,
                    }
                } else {
                    AccessibilityError::NotConnected
                })
            }
            answered => Self::Answered(Box::new(answered)),
        }
    }

    /// Whether the app answered that it knows no such call. A toolkit may say so of a
    /// member it lacks as it does of an object that is gone.
    pub(crate) fn is_unknown_call(&self) -> bool {
        let (Self::Gone(source) | Self::Answered(source)) = self else {
            return false;
        };
        matches!(
            **source,
            fdo::Error::UnknownObject(_)
                | fdo::Error::UnknownMethod(_)
                | fdo::Error::UnknownInterface(_)
                | fdo::Error::NotSupported(_)
        )
    }

    /// The error of a call on an interface its node has, where a missing
    /// member therefore means a missing node.
    pub(crate) fn on_offered(self, op: &'static str) -> AccessibilityError {
        match self {
            Self::Gone(_) => AccessibilityError::NodeGone,
            Self::Answered(source) => match *source {
                fdo::Error::UnknownMethod(_) | fdo::Error::UnknownInterface(_) => {
                    AccessibilityError::NodeGone
                }
                fdo::Error::NotSupported(_) => AccessibilityError::Refused { op },
                _ => AccessibilityError::Bus { op, source },
            },
            Self::Transport(error) => error,
        }
    }

    pub(crate) fn on_acting(self, op: &'static str) -> AccessibilityError {
        match self.on_offered(op) {
            AccessibilityError::Timeout { op, after } => {
                AccessibilityError::MaybeDone { op, after }
            }
            error => error,
        }
    }
}

#[cfg(test)]
mod tests {
    use zbus::message::Message;

    use super::*;

    fn error_reply(name: &str) -> zbus::Error {
        let call = Message::method_call("/org/a11y/atspi/accessible/7", "GetRole")
            .build(&())
            .expect("a call with no body");
        Message::error(&call.header(), name)
            .build(&"no such thing")
            .expect("an error with a message")
            .into()
    }

    #[test]
    fn a_reply_that_means_the_node_left_the_bus_reads_as_gone() {
        for name in [
            "UnknownObject",
            "ServiceUnknown",
            "NameHasNoOwner",
            "NoReply",
        ] {
            let reply = error_reply(&format!("org.freedesktop.DBus.Error.{name}"));
            assert!(
                matches!(Failure::of("GetRole", reply), Failure::Gone(_)),
                "{name}"
            );
        }

        let missing_member = error_reply("org.freedesktop.DBus.Error.UnknownMethod");
        assert!(matches!(
            Failure::of("GetRole", missing_member).on_offered("GetRole"),
            AccessibilityError::NodeGone
        ));

        let refused = error_reply("org.freedesktop.DBus.Error.Failed");
        assert!(matches!(
            Failure::of("GetRole", refused).on_offered("GetRole"),
            AccessibilityError::Bus { op: "GetRole", .. }
        ));
    }
}
