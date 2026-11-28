use super::*;

fn id(kind: u32, stream: u32) -> CommandId {
    CommandId {
        kind,
        stream,
        sequence: 7,
        options: 0,
        context: 0x1234,
    }
}

fn activate(stream: u32, channels: u32) -> Activate {
    Activate {
        id: id(ACTIVATE, stream),
        channels,
        init_length: 0,
        init: 0,
        start_pitch: 1.0,
        processing_length: 0,
        processing: 0,
    }
}

fn input(streams: u32, per_stream: u32, options: u32) -> ConnectInput {
    ConnectInput {
        process: 1,
        streams,
        commands_per_stream: per_stream,
        memory: 0x4_0000,
        frames_per_output: 0,
        options,
    }
}

/// A CELT packet of 20 ms (960 frames): config 31, one frame.
const PACKET: [u8; 3] = [31 << 3, 0xaa, 0x55];

fn process(stream: u32, base: *mut u8, out: usize, frames: u32) -> Process {
    Process {
        id: id(PROCESS, stream),
        pitch_ramp: 0.0,
        target_pitch: 1.0,
        first_frame: 0,
        frame_count: frames,
        input_length: 3,
        input: base as u64,
        output_length: 960 * 8,
        output: base.wrapping_add(out) as u64,
    }
}

fn enqueue<T>(xapu: &Xapu, handle: usize, command: &T) -> Result<u32, HRESULT> {
    // SAFETY: our own command, packet and output in the connection memory.
    unsafe { xapu.enqueue(handle, std::ptr::from_ref(command).cast()) }
}

#[test]
fn packet_lengths_come_from_the_table_of_contents() {
    assert_eq!(packet_frames(&[31 << 3]), Some(960));
    assert_eq!(packet_frames(&[0]), Some(480));
    assert_eq!(packet_frames(&[3 << 3 | 1]), Some(2 * 2880));
    assert_eq!(packet_frames(&[16 << 3 | 3, 6]), Some(6 * 120));
    assert_eq!(packet_frames(&[3 << 3 | 3, 3]), None, "180 ms is too long");
    assert_eq!(packet_frames(&[16 << 3 | 3, 0]), None);
    assert_eq!(packet_frames(&[]), None);
}

#[test]
fn commands_decode_in_order_and_queues_have_their_size() {
    let xapu = Xapu::new(SilentOpus::boxed);
    let (handle, output) = xapu.connect(&input(256, 2, 1)).unwrap();
    let base = output.memory.cast::<u8>();
    // SAFETY: inside the connection memory.
    unsafe { std::ptr::copy_nonoverlapping(PACKET.as_ptr(), base, 3) };
    // SAFETY: inside the connection memory.
    unsafe { base.wrapping_add(0x1000).write_bytes(0x77, 960 * 8) };
    assert_eq!(enqueue(&xapu, handle, &activate(3, 2)), Ok(1));
    let decode = process(3, base, 0x1000, 960);
    assert_eq!(enqueue(&xapu, handle, &decode), Ok(2));
    assert_eq!(enqueue(&xapu, handle, &decode), Err(QUEUE_FULL));
    assert_eq!(xapu.result_count(handle), (2, 0));
    let first = xapu.dequeue(handle).unwrap();
    let (kind, error, context) = (first.id.kind, first.error, first.id.context);
    assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
    let second = xapu.dequeue(handle).unwrap();
    let (frames, length, error) = (second.frames, second.output_length, second.error);
    assert_eq!((frames, length, error), (960, 960 * 8, S_OK));
    // SAFETY: inside the connection memory.
    let out = unsafe { std::slice::from_raw_parts(base.wrapping_add(0x1000), 960 * 8) };
    assert!(out.iter().all(|&b| b == 0), "silence");
    assert_eq!(xapu.dequeue(handle).map(|r| r.frames), Err(PENDING_RESULTS));
    assert_eq!(xapu.result_count(handle), (0, 2));
    assert_eq!(xapu.disconnect(handle), S_OK);
    assert_eq!(xapu.disconnect(handle), E_INVALIDARG);
    assert_eq!(xapu.open(), 0);
}

#[test]
fn stream_errors_are_in_the_result() {
    let xapu = Xapu::new(SilentOpus::boxed);
    let (handle, output) = xapu.connect(&input(4, 4, 0)).unwrap();
    let base = output.memory.cast::<u8>();
    for channels in [0, 3, u32::MAX] {
        assert!(enqueue(&xapu, handle, &activate(0, channels)).is_ok());
        let error = xapu.dequeue(handle).unwrap().error;
        assert_eq!(error, E_INVALIDARG, "{channels} channels");
    }
    assert!(enqueue(&xapu, handle, &process(1, base, 0x1000, 960)).is_ok());
    let error = xapu.dequeue(handle).unwrap().error;
    assert_eq!(error, INVALID_STREAM);
    assert!(enqueue(&xapu, handle, &activate(1, 1)).is_ok());
    assert!(enqueue(&xapu, handle, &activate(1, 1)).is_ok());
    let errors = [xapu.dequeue(handle), xapu.dequeue(handle)].map(|r| r.unwrap().error);
    assert_eq!(errors, [S_OK, ALREADY_ACTIVE]);
    assert_eq!(enqueue(&xapu, handle, &activate(9, 1)), Err(INVALID_STREAM));
    assert_eq!(enqueue(&xapu, handle, &id(99, 0)), Err(INVALID_COMMAND));
    // An empty packet does not decode.
    let mut empty = process(1, base, 0x1000, 960);
    empty.input_length = 0;
    assert!(enqueue(&xapu, handle, &empty).is_ok());
    let error = xapu.dequeue(handle).unwrap().error;
    assert_eq!(error, E_INVALIDARG);
    assert_eq!(xapu.disconnect(handle), S_OK);
}

#[test]
fn output_is_cut_to_room_first_frame_and_count() {
    let xapu = Xapu::new(SilentOpus::boxed);
    let (handle, output) = xapu.connect(&input(1, 4, DEINTERLEAVED_OUTPUT)).unwrap();
    let base = output.memory.cast::<u8>();
    // SAFETY: inside the connection memory.
    unsafe { std::ptr::copy_nonoverlapping(PACKET.as_ptr(), base, 3) };
    assert!(enqueue(&xapu, handle, &activate(0, 2)).is_ok());
    let mut cut = process(0, base, 0x2001, 960);
    cut.first_frame = 900;
    cut.output_length = 40 * 8;
    assert!(enqueue(&xapu, handle, &cut).is_ok());
    let results = [xapu.dequeue(handle), xapu.dequeue(handle)];
    let frames = results[1].map(|r| (r.frames, r.output_length));
    assert_eq!(frames, Ok((40, 320)));
    assert_eq!(xapu.disconnect(handle), S_OK);
}

#[test]
fn bad_connections_are_refused() {
    let xapu = Xapu::new(SilentOpus::boxed);
    assert_eq!(
        xapu.connect(&input(0, 2, 0)).map(|c| c.0),
        Err(E_INVALIDARG)
    );
    assert_eq!(
        xapu.connect(&input(1, 17, 0)).map(|c| c.0),
        Err(E_INVALIDARG)
    );
    let mut convert = input(1, 2, 0);
    convert.process = 2;
    assert_eq!(xapu.connect(&convert).map(|c| c.0), Err(E_NOTIMPL));
    assert_eq!(xapu.dequeue(0x1234).map(|r| r.frames), Err(E_INVALIDARG));
    assert_eq!(xapu.result_count(0), (0, 0));
}

/// The installed decoder turns an encoded tone into the samples
/// `vi-formats` decodes it to, written interleaved into the output.
#[test]
fn the_installed_decoder_decodes_an_encoded_tone() {
    let mut encoder =
        opus_pure::OpusEncoder::new(48_000, 2, opus_pure::Application::Audio).unwrap();
    let tone: Vec<f32> = (0..960 * 2)
        .map(|i| {
            let t = f64::from(u32::try_from(i / 2).unwrap()) / 48_000.0;
            let sample = (2.0 * std::f64::consts::PI * 440.0 * t).sin() * 0.5;
            #[expect(clippy::cast_possible_truncation, reason = "a test signal in f32")]
            let sample = sample as f32;
            sample
        })
        .collect();
    let mut packet = vec![0_u8; 1500];
    let len = encoder.encode(&tone, 960, &mut packet).unwrap();
    packet.truncate(len);
    let xapu = Xapu::new(FormatsOpus::boxed);
    let (handle, output) = xapu.connect(&input(1, 4, 0)).unwrap();
    let base = output.memory.cast::<u8>();
    // SAFETY: inside the connection memory.
    unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, len) };
    assert!(enqueue(&xapu, handle, &activate(0, 2)).is_ok());
    let mut decode = process(0, base, 0x1000, 960);
    decode.input_length = u32::try_from(len).unwrap();
    assert!(enqueue(&xapu, handle, &decode).is_ok());
    let results = [xapu.dequeue(handle), xapu.dequeue(handle)];
    let (frames, error) = results[1].map(|r| (r.frames, r.error)).unwrap();
    assert_eq!((frames, error), (960, S_OK));
    let mut direct = vi_formats::opus::Decoder::new(2).unwrap();
    let mut expected = vec![0.0_f32; 960 * 2];
    assert_eq!(direct.decode(&packet, &mut expected), Ok(960));
    // SAFETY: inside the connection memory.
    let out = unsafe { std::slice::from_raw_parts(base.wrapping_add(0x1000), 960 * 8) };
    let samples: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    assert!(
        samples
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(samples.iter().any(|s| s.abs() > 0.1), "not silent");
    assert_eq!(xapu.disconnect(handle), S_OK);
}

#[test]
fn a_result_event_is_made_and_signalled() {
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let xapu = Xapu::new(SilentOpus::boxed);
    let (handle, output) = xapu.connect(&input(1, 2, RESULT_EVENT)).unwrap();
    assert!(!output.result_event.is_null());
    let mut command = activate(0, 1);
    command.id.options = SIGNAL;
    assert!(enqueue(&xapu, handle, &command).is_ok());
    // SAFETY: the connection's own event, open until it disconnects.
    assert_eq!(unsafe { WaitForSingleObject(output.result_event, 0) }, 0);
    assert_eq!(xapu.disconnect(handle), S_OK);
}
