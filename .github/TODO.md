# TODO

Refactoring

- [x] Refactor for C++23
- [x] Proper err propagation
- [x] Code cleanup
- [ ] Pool Allocator

Known issues

- [ ] `allocator.hpp` doesn't compile once instantiated: passes `allocatorPolicy` where `allocate`/`deallocate` expect `allocKind`; `HostMappedDeleter` doesn't pass a stream; `DeviceDeleter`/`ManagedDeleter` store a `Stream&` that can dangle
- [ ] `NdArray::release()` frees the buffer it returns
- [ ] Move-assigning an empty `NdArray` doesn't clear the target
- [ ] `src/tests/main.cpp` benchmark depends on benchtools, which is no longer fetched (removed from the tests build)
