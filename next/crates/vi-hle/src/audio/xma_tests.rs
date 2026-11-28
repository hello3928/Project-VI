use super::*;
use crate::audio::xma_frames::PACKET_BITS;
use crate::audio::xma_frames::tests::three_frames_per_packet;

/// A heap holding two packets of three frames each, and a ring of `blocks`
/// blocks filled with 0x55; their device addresses.
fn setup(heap: &ApuHeap, blocks: u32) -> (u32, u32) {
    let stream = three_frames_per_packet(2);
    let (_, input) = heap.alloc(0x1000, 0x800).unwrap();
    assert!(heap.copy_to(input, &stream));
    let ring_bytes = blocks as usize * BLOCK_BYTES;
    let (_, ring) = heap
        .alloc(u32::try_from(ring_bytes * 2).unwrap(), 0x100)
        .unwrap();
    assert!(heap.copy_to(ring, &vec![0x55; ring_bytes * 2]));
    (input, ring)
}

/// A context over `words`: input 0 valid with two packets, a ring of
/// `blocks` blocks, writable, 48 kHz mono, reading from the first frame.
fn context(words: &mut [u32; CONTEXT_WORDS], input: u32, ring: u32, blocks: u32) -> Context {
    // SAFETY: a local array of 16 words that outlives the context's use.
    let context = unsafe { Context::new(NonNull::from(&mut words[0])) };
    context.set_word(0, 2 | 1 << 20 | blocks << 22);
    context.set_word(1, 1 << 31 | 3 << 27);
    context.set_word(2, 32);
    context.set_word(5, input);
    context.set_word(7, ring);
    context
}

fn ring(heap: &ApuHeap, ring: u32, blocks: u32) -> Vec<u8> {
    heap.with_bytes(ring, blocks as usize * BLOCK_BYTES * 2, <[u8]>::to_vec)
        .unwrap()
}

#[test]
fn a_voice_fills_its_ring_until_full_then_until_its_input_ends() {
    let heap = ApuHeap::new();
    let (input, ring_apu) = setup(&heap, 4);
    let mut words = [0; CONTEXT_WORDS];
    let context = context(&mut words, input, ring_apu, 4);
    let mut voice = Voice::enable(context, SilentXma::boxed);
    let (mut scratch, counters) = (Scratch::new(), XmaCounters::default());
    pump(context, &mut voice, &heap, &mut scratch, &counters);
    assert_eq!((context.get(WRITE_BLOCK), context.get(WRITABLE)), (0, 0));
    let bytes = ring(&heap, ring_apu, 4);
    assert!(bytes[..4 * BLOCK_BYTES].iter().all(|&b| b == 0));
    assert!(bytes[4 * BLOCK_BYTES..].iter().all(|&b| b == 0x55));
    for _ in 0..20 {
        advance_read(context, 4);
        pump(context, &mut voice, &heap, &mut scratch, &counters);
        if context.get(ERROR) == 1 && context.get(WRITABLE) == 1 {
            break;
        }
    }
    // Six frames of 512 samples: 24 blocks.
    assert_eq!(voice.produced, 6 * FRAME_SAMPLES);
    assert_eq!(counters.frames.load(Ordering::Relaxed), 6);
    assert_eq!(context.get(VALID_INPUTS), 0, "input used up");
    assert_eq!(context.get(ERROR_STATUS), INPUT_INVALID);
}

/// The installed decoder runs a voice at the pace the silent one does:
/// the test frames are valid frames that code no coefficients (one
/// 512-sample subframe, nothing transmitted), so each decodes to a frame of
/// silence, and the voice ends with its input.
#[test]
fn a_voice_with_the_installed_decoder_runs_to_the_end_of_its_input() {
    let heap = ApuHeap::new();
    let (input, ring_apu) = setup(&heap, 4);
    let mut words = [0; CONTEXT_WORDS];
    let context = context(&mut words, input, ring_apu, 4);
    let mut voice = Voice::enable(context, FormatsXma::boxed);
    let (mut scratch, counters) = (Scratch::new(), XmaCounters::default());
    for _ in 0..20 {
        pump(context, &mut voice, &heap, &mut scratch, &counters);
        if context.get(ERROR) == 1 && context.get(WRITABLE) == 1 {
            break;
        }
        advance_read(context, 4);
    }
    assert_eq!(voice.produced, 6 * FRAME_SAMPLES);
    assert_eq!(counters.frames.load(Ordering::Relaxed), 6);
    assert_eq!(counters.bad_frames.load(Ordering::Relaxed), 0);
    assert!(
        ring(&heap, ring_apu, 4)[..4 * BLOCK_BYTES]
            .iter()
            .all(|&b| b == 0)
    );
    assert_eq!(context.get(ERROR_STATUS), INPUT_INVALID);
}

#[test]
fn a_read_block_past_the_ring_end_wraps() {
    let heap = ApuHeap::new();
    let (input, ring_apu) = setup(&heap, 4);
    let mut words = [0; CONTEXT_WORDS];
    let context = context(&mut words, input, ring_apu, 4);
    // Looping forever over the whole stream; read block 6 is block 2.
    context.set(LOOP_COUNT, 255);
    context.set_word(3, 32);
    context.set_word(4, u32::try_from(PACKET_BITS + 32 + 2 * 31).unwrap());
    context.set_word(9, 6);
    let mut voice = Voice::enable(context, SilentXma::boxed);
    let (mut scratch, counters) = (Scratch::new(), XmaCounters::default());
    pump(context, &mut voice, &heap, &mut scratch, &counters);
    assert_eq!((context.get(WRITE_BLOCK), context.get(WRITABLE)), (2, 0));
    let bytes = ring(&heap, ring_apu, 4);
    assert!(bytes[..2 * BLOCK_BYTES].iter().all(|&b| b == 0));
    assert!(bytes[2 * BLOCK_BYTES..].iter().all(|&b| b == 0x55));
}

#[test]
fn a_write_block_past_the_ring_end_wraps_and_stays_in_the_ring() {
    let heap = ApuHeap::new();
    let (input, ring_apu) = setup(&heap, 4);
    let mut words = [0; CONTEXT_WORDS];
    let context = context(&mut words, input, ring_apu, 4);
    context.set(WRITE_BLOCK, 6);
    context.set_word(9, 1);
    let mut voice = Voice::enable(context, SilentXma::boxed);
    let (mut scratch, counters) = (Scratch::new(), XmaCounters::default());
    pump(context, &mut voice, &heap, &mut scratch, &counters);
    assert_eq!((context.get(WRITE_BLOCK), context.get(WRITABLE)), (1, 0));
    let bytes = ring(&heap, ring_apu, 4);
    let block = |n: usize| &bytes[n * BLOCK_BYTES..(n + 1) * BLOCK_BYTES];
    assert!([0, 2, 3].iter().all(|&n| block(n).iter().all(|&b| b == 0)));
    assert!(block(1).iter().all(|&b| b == 0x55));
    assert!(bytes[4 * BLOCK_BYTES..].iter().all(|&b| b == 0x55));
}

#[test]
fn a_loop_cuts_its_last_frame_and_skips_into_its_first() {
    let heap = ApuHeap::new();
    let (input, ring_apu) = setup(&heap, 4);
    let mut words = [0; CONTEXT_WORDS];
    let context = context(&mut words, input, ring_apu, 4);
    // One loop over frames 1 and 2 (bits 32 and 63): it ends after the
    // second frame's second subframe and restarts two subframes in.
    context.set(LOOP_COUNT, 1);
    context.set(LOOP_END_SUBFRAME, 1);
    context.set(LOOP_SKIP, 2);
    context.set_word(3, 32);
    context.set_word(4, 63);
    let mut voice = Voice::enable(context, SilentXma::boxed);
    let (mut scratch, counters) = (Scratch::new(), XmaCounters::default());
    let mut step = |expect_next: u32| {
        let before = voice.pcm.len();
        decode_next(context, &mut voice, &heap, &mut scratch, &counters);
        assert_eq!(context.get(READ_BIT), expect_next);
        voice.pcm.len() - before
    };
    let subframe = SUBFRAME_SAMPLES;
    assert_eq!(step(63), 4 * subframe, "before the loop: a whole frame");
    assert_eq!(step(32), 2 * subframe, "the loop's last frame, cut");
    assert_eq!(context.get(LOOP_COUNT), 0, "the loop taken");
    assert_eq!(
        step(63),
        2 * subframe,
        "the loop's first frame, skipped into"
    );
    assert_eq!(step(94), 4 * subframe, "no loops left");
}

#[test]
fn start_skips_and_stereo_take_their_share() {
    let heap = ApuHeap::new();
    let (input, ring_apu) = setup(&heap, 4);
    let mut words = [0; CONTEXT_WORDS];
    let context = context(&mut words, input, ring_apu, 4);
    context.set(STEREO, 1);
    context.set(START_SKIP, 1);
    let mut voice = Voice::enable(context, SilentXma::boxed);
    let (mut scratch, counters) = (Scratch::new(), XmaCounters::default());
    decode_next(context, &mut voice, &heap, &mut scratch, &counters);
    assert_eq!(voice.pcm.len(), (FRAME_SAMPLES - SUBFRAME_SAMPLES) * 2);
}

#[test]
fn an_input_outside_the_heap_ends_the_voice() {
    let heap = ApuHeap::new();
    let mut words = [0; CONTEXT_WORDS];
    let context = context(&mut words, 0x7000_0000, 0x7100_0000, 4);
    let mut voice = Voice::enable(context, SilentXma::boxed);
    let (mut scratch, counters) = (Scratch::new(), XmaCounters::default());
    pump(context, &mut voice, &heap, &mut scratch, &counters);
    assert_eq!(context.get(VALID_INPUTS), 0);
    assert_eq!(context.get(ERROR_STATUS), INPUT_INVALID);
    assert_eq!(voice.produced, 0);
}

#[test]
fn moving_the_read_block_wraps_huge_counts() {
    let mut words = [0; CONTEXT_WORDS];
    let context = context(&mut words, 0, 0, 4);
    context.set(READ_BLOCK, 3);
    context.set(WRITABLE, 0);
    advance_read(context, u32::MAX);
    assert_eq!(context.get(READ_BLOCK), 2);
    assert_eq!(context.get(WRITABLE), 1);
}
