fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:pvi-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}
