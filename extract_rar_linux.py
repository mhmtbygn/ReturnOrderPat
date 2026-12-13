from ctypes import CDLL, POINTER, c_char_p, c_int, c_void_p, c_size_t, c_ssize_t, create_string_buffer, byref
from pathlib import Path
from sys import argv

lib = CDLL('libarchive.so.13')
def bind(name, result, *parameters):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, parameters
    return f

create = bind('archive_read_new', c_void_p)
support = bind('archive_read_support_format_rar5', c_int, c_void_p)
open_archive = bind('archive_read_open_filename', c_int, c_void_p, c_char_p, c_size_t)
next_header = bind('archive_read_next_header', c_int, c_void_p, POINTER(c_void_p))
name = bind('archive_entry_pathname', c_char_p, c_void_p)
size = bind('archive_entry_size', c_ssize_t, c_void_p)
read = bind('archive_read_data', c_ssize_t, c_void_p, c_void_p, c_size_t)
error = bind('archive_error_string', c_char_p, c_void_p)
close = bind('archive_read_free', c_int, c_void_p)

archive = create()
support(archive)
assert open_archive(archive, argv[1].encode(), 10240) == 0, error(archive)
entry, buffer = c_void_p(), create_string_buffer(1 << 20)
try:
    while True:
        status = next_header(archive, byref(entry))
        if status == 1:
            break
        assert status == 0, error(archive)
        relative = Path(name(entry).decode())
        print(relative, size(entry))
        if size(entry) > 0 and len(argv) == 3:
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Invalid archive path {relative}')
            destination = Path(argv[2]) / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('wb') as output:
                while (count := read(archive, buffer, len(buffer))) > 0:
                    output.write(buffer.raw[:count])
                assert count == 0, error(archive)
finally:
    close(archive)
