# Media file export path templates

The Media files ZIP export uses a path template for each included media file. Use `/` to separate folders and the last component as the filename. A media file is exported once, even when it contains multiple observations. The metadata export retains the observation records.

## Placeholders

| Placeholder | Meaning |
| --- | --- |
| `{hash}` | Full stored media-file name without extension (normally a hash). |
| `{hash:8}` | First eight characters of the hash. |
| `{species}` | Unique species name, `mixed_species` for multiple species, or `unknown_species`. |
| `{species_list}` | All distinct species names, joined with `+`. |
| `{species_list:2}` | At most two species names, followed by `+Nmore` if additional species exist. |
| `{identity}` | Unique identity name, `mixed_identity` for multiple identities, or `unknown_identity`. |
| `{identity_list}` | All distinct identity names, joined with `+`. |
| `{identity_list:3}` | At most three identity names, followed by `+Nmore` if additional identities exist. |
| `{locality}` | The media file's locality, or `unknown_locality`. |
| `{original_name}` | Original filename without extension. |
| `{date}` | Capture date (`YYYY-MM-DD`), or `unknown_date`. |
| `{mediafile_id}` | Media file database ID. |
| `{.ext}` or `{dotext}` | Extension including the leading dot. |
| `{ext}` | Extension without the leading dot. |

List names are sorted, deduplicated and sanitized for use in paths. The limit must be a positive integer. For example, five identities `A`, `B`, `C`, `D`, `E` produce `A+B+C+2more` with `{identity_list:3}`. When the number of values is within the limit, no suffix is added. Unknown identities and species use their corresponding unknown labels.

The predefined layouts use `{hash:8}`. For example:

```text
{species}/{identity}/{hash:8}_{species}_{identity}{.ext}
{identity}/{hash:8}_{species_list:2}_{identity_list:3}{.ext}
{hash:8}{.ext}
```

If two media files produce the same path (including case-insensitive matches), the export adds a suffix such as `__2` before the extension. The `+` character is valid in Windows filenames.

## Uploaded archive ZIP names

For exports directly from an upload, the generated archive name includes the first locality by default. If seven localities are present, an example is `mediafiles_uploaded_archive_bobri.vrch+6more.20261217_171808.zip`.

The direct media-file ZIP download endpoint accepts the optional query parameter `archive_locality_limit`, a positive integer, to change this limit. For example, `archive_locality_limit=3` includes at most three locality names. The `{locality}` placeholder in a per-media-file path still refers to the single locality of that media file.

Shorter names help reduce Windows path-length problems; the total extraction path also depends on the destination folder and any custom template components.
