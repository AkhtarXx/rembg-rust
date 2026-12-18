//! Subcommand implementations for the `rembg` CLI.
//!
//! The `p` (folder) and `s` (server) modules are owned by the parallel
//! workstream and are added here when the branches are integrated:
//!
//! ```ignore
//! pub mod p;
//! pub mod s;
//! pub use p::PCommand;
//! pub use s::SCommand;
//! ```

pub mod b;
pub mod d;
pub mod i;
pub mod m;

pub use b::BCommand;
pub use d::DCommand;
pub use i::ICommand;
pub use m::MCommand;
