//! The `mp_sqrtrem` and `mp_recip` hooks are libbf's kernels.
use libbeef::mp_sqrtrem;

#[test]
fn mp_sqrtrem_single_limb_root() {
    // n = 1 goes through mp_sqrtrem2: (2^63 + 5)^2 + 7
    let s = (1u128 << 63) + 5;
    let a = s * s + 7;
    let (root, rem) = mp_sqrtrem(&[a as u64, (a >> 64) as u64]);
    assert_eq!(root, vec![s as u64]);
    assert_eq!(rem, vec![7]);
}

#[test]
#[should_panic]
fn mp_sqrtrem_needs_an_even_number_of_limbs() {
    let _ = mp_sqrtrem(&[5, 7, 1 << 63]);
}

#[test]
#[should_panic]
fn mp_sqrtrem_needs_a_normalized_input() {
    let _ = mp_sqrtrem(&[5, 7, 8, 1]);
}
