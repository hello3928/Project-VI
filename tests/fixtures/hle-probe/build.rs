fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:pvi-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
    // The stand-in executable exports its allocation hooks, as titles do.
    println!("cargo:rustc-link-arg-bin=hle-probe-title=/EXPORT:__XMemAllocationHooks__,DATA");
}
