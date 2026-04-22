// Upload AJAX
$('#uploadForm').submit(function(e){
    e.preventDefault();
    var formData = new FormData(this);
    $.ajax({
        url: '/upload',
        type: 'POST',
        data: formData,
        contentType:false,
        processData:false,
        success:function(res){
            $('#result').html('<p>'+res.message+'</p><p>Output: <a href="'+res.output+'" target="_blank">'+res.output+'</a></p>');
        }
    });
});
