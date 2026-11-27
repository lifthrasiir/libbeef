//! Storage for the caches that libbf keeps in its `bf_context_t`: the
//! constants pi and log(2), and the NTT tables.
//!
//! With the `std` feature every thread has its own caches. Without it they
//! are global and guarded by a spin lock, or recomputed by every operation
//! on targets without atomic compare-and-swap.

/// Defines a cache slot holding a lazily initialized `$t`.
macro_rules! cache_slot {
    ($name:ident: $t:ty) => {
        #[cfg(feature = "std")]
        std::thread_local! {
            static $name: core::cell::RefCell<Option<$t>> =
                const { core::cell::RefCell::new(None) };
        }
        #[cfg(all(not(feature = "std"), target_has_atomic = "8"))]
        static $name: $crate::float::cache::SpinCell<$t> = $crate::float::cache::SpinCell::new();
        #[cfg(all(not(feature = "std"), not(target_has_atomic = "8")))]
        static $name: $crate::float::cache::NoCache = $crate::float::cache::NoCache;
    };
}
pub(crate) use cache_slot;

#[cfg(feature = "std")]
type Slot<T> = std::thread::LocalKey<core::cell::RefCell<Option<T>>>;

/// Runs `f` on the value of `slot`, initializing it with `init` if needed.
#[cfg(feature = "std")]
pub(crate) fn with<T, R>(
    slot: &'static Slot<T>,
    init: impl FnOnce() -> T,
    f: impl FnOnce(&mut T) -> R,
) -> R {
    slot.with(|cell| f(cell.borrow_mut().get_or_insert_with(init)))
}

/// Drops the value of `slot`.
#[cfg(feature = "std")]
pub(crate) fn clear<T>(slot: &'static Slot<T>) {
    slot.with(|cell| *cell.borrow_mut() = None);
}

/// A global value guarded by a spin lock.
#[cfg(all(not(feature = "std"), target_has_atomic = "8"))]
pub(crate) struct SpinCell<T> {
    locked: core::sync::atomic::AtomicBool,
    value: core::cell::UnsafeCell<Option<T>>,
}

// SAFETY: the value is only accessed while holding the lock.
#[cfg(all(not(feature = "std"), target_has_atomic = "8"))]
unsafe impl<T: Send> Sync for SpinCell<T> {}

#[cfg(all(not(feature = "std"), target_has_atomic = "8"))]
impl<T> SpinCell<T> {
    pub(crate) const fn new() -> Self {
        Self {
            locked: core::sync::atomic::AtomicBool::new(false),
            value: core::cell::UnsafeCell::new(None),
        }
    }

    fn lock(&self) -> SpinGuard<'_, T> {
        use core::sync::atomic::Ordering;
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        SpinGuard(self)
    }
}

#[cfg(all(not(feature = "std"), target_has_atomic = "8"))]
struct SpinGuard<'a, T>(&'a SpinCell<T>);

#[cfg(all(not(feature = "std"), target_has_atomic = "8"))]
impl<T> SpinGuard<'_, T> {
    fn value(&mut self) -> &mut Option<T> {
        // SAFETY: the guard holds the lock, and borrows of the value do not
        // outlive the guard.
        unsafe { &mut *self.0.value.get() }
    }
}

#[cfg(all(not(feature = "std"), target_has_atomic = "8"))]
impl<T> Drop for SpinGuard<'_, T> {
    fn drop(&mut self) {
        self.0
            .locked
            .store(false, core::sync::atomic::Ordering::Release);
    }
}

#[cfg(all(not(feature = "std"), target_has_atomic = "8"))]
pub(crate) fn with<T, R>(
    slot: &'static SpinCell<T>,
    init: impl FnOnce() -> T,
    f: impl FnOnce(&mut T) -> R,
) -> R {
    let mut guard = slot.lock();
    f(guard.value().get_or_insert_with(init))
}

#[cfg(all(not(feature = "std"), target_has_atomic = "8"))]
pub(crate) fn clear<T>(slot: &'static SpinCell<T>) {
    *slot.lock().value() = None;
}

/// No storage at all: every use starts from a fresh value.
#[cfg(all(not(feature = "std"), not(target_has_atomic = "8")))]
pub(crate) struct NoCache;

#[cfg(all(not(feature = "std"), not(target_has_atomic = "8")))]
pub(crate) fn with<T, R>(
    _slot: &'static NoCache,
    init: impl FnOnce() -> T,
    f: impl FnOnce(&mut T) -> R,
) -> R {
    f(&mut init())
}

#[cfg(all(not(feature = "std"), not(target_has_atomic = "8")))]
pub(crate) fn clear(_slot: &'static NoCache) {}
