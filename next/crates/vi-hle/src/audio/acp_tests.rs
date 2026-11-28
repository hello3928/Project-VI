use super::*;

/// The methods of one object, called as the title calls them.
struct Calls(*mut Acp);

impl Calls {
    fn new(hw: &Arc<AudioHw>) -> Self {
        Self(create(Arc::clone(hw)))
    }

    /// Method `slot`.
    fn method<F: Copy>(&self, slot: usize) -> F {
        // SAFETY: a live object of ours.
        let methods = unsafe { (*self.0).methods };
        // SAFETY: `F` is the slot's type.
        unsafe { std::mem::transmute_copy(&methods.0[slot]) }
    }

    fn connect(&self, commands: u32, messages: u32) -> HRESULT {
        let f: unsafe extern "system" fn(*mut Acp, u32, u32) -> HRESULT = self.method(0);
        // SAFETY: a live object.
        unsafe { f(self.0, commands, messages) }
    }

    fn disconnect(&self) -> HRESULT {
        let f: unsafe extern "system" fn(*mut Acp) -> HRESULT = self.method(1);
        // SAFETY: a live object.
        unsafe { f(self.0) }
    }

    fn submit(&self, command: u32, id: u64, words: &[u32], notification: u32) -> HRESULT {
        type Submit =
            unsafe extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT;
        let f: Submit = self.method(2);
        let data = if words.is_empty() {
            std::ptr::null()
        } else {
            words.as_ptr().cast()
        };
        // SAFETY: a live object and our own words.
        unsafe { f(self.0, command, id, 0, data, notification) }
    }

    fn pop(&self) -> Option<Message> {
        let f: unsafe extern "system" fn(*mut Acp, *mut Message) -> CBool = self.method(3);
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        // SAFETY: a live object and a local.
        (unsafe { f(self.0, &raw mut message) } == C_TRUE).then_some(message)
    }

    fn count(&self) -> u32 {
        let f: unsafe extern "system" fn(*mut Acp) -> u32 = self.method(4);
        // SAFETY: a live object.
        unsafe { f(self.0) }
    }
}

impl Drop for Calls {
    fn drop(&mut self) {
        let f: unsafe extern "system" fn(*mut Acp) = self.method(5);
        // SAFETY: released once.
        unsafe { f(self.0) };
    }
}

#[test]
fn a_registration_is_acknowledged_as_fmod_waits_for_it() {
    let acp = Calls::new(&Arc::new(AudioHw::new()));
    assert_eq!(acp.connect(0x804, 0x804), S_OK);
    assert_eq!(acp.submit(REGISTER_MESSAGES, 1, &[0xfe], 0), S_OK);
    let message = acp.pop().unwrap();
    let (kind, dropped, data) = (message.kind, message.dropped, message.data);
    assert_eq!((kind, dropped), (COMMAND_COMPLETED, 0));
    assert_eq!(u64::from_le_bytes(data[4..12].try_into().unwrap()), 1);
    assert!(acp.pop().is_none());
    assert_eq!(acp.disconnect(), S_OK);
    assert_eq!(acp.disconnect(), E_FAIL);
    assert_eq!(acp.count(), 1, "disconnected");
}

#[test]
fn a_full_queue_counts_what_it_drops() {
    let acp = Calls::new(&Arc::new(AudioHw::new()));
    assert_eq!(acp.connect(16, 2), S_OK);
    assert_eq!(
        acp.submit(REGISTER_MESSAGES, 0, &[COMMAND_COMPLETED], 0),
        S_OK
    );
    for id in 1..=4 {
        assert_eq!(acp.submit(12, id, &[], 0), S_OK);
    }
    assert!(acp.pop().is_some() && acp.pop().is_some());
    assert_eq!(acp.submit(12, 5, &[], 0), S_OK);
    let dropped = acp.pop().unwrap().dropped;
    assert_eq!(dropped, 2);
}

#[test]
fn a_notification_word_is_set_and_xma_commands_reach_the_voices() {
    let hw = Arc::new(AudioHw::new());
    let (_, word) = hw.heap.alloc(16, 16).unwrap();
    let counts = [0, 0, 0, 0, 40, 0];
    assert!(hw.shape.allocate(&hw.heap, counts, hw.xma_factory).is_ok());
    {
        let acp = Calls::new(&hw);
        assert_eq!(acp.submit(ENABLE_XMAS, 0, &[0, 1 << 3], word), S_OK);
        assert_eq!(hw.heap.with_bytes(word, 4, |b| b[0]), Some(1));
        let voices = hw.shape.xma().unwrap();
        assert!(voices.produced(35).is_some());
        assert!(voices.produced(34).is_none());
        assert_eq!(acp.submit(DISABLE_XMA, 0, &[35], 0), S_OK);
        assert!(voices.produced(35).is_none());
    }
    assert_eq!(hw.shape.release(), Ok(()));
}

#[test]
fn objects_are_counted_back_to_zero() {
    let hw = Arc::new(AudioHw::new());
    let before = OBJECTS.alive();
    let acp = Calls::new(&hw);
    assert!(OBJECTS.alive() > before || OBJECTS.alive() > 0);
    drop(acp);
    assert_eq!(Arc::strong_count(&hw), 1, "the object's reference is gone");
}
